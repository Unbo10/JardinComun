"""
eval_sam2.py

Score SAM2's per-pot segmentation with the same instance-level Normalized
Surface Dice (NSD) metric the StarDist and Ellipse-RCNN pipelines report
(see surface_metrics.py), in two modes:

    gt            -- crop pots from the ground-truth (Label Studio) pot
                      ellipses. Isolates SAM2's own mask quality from any
                      pot-detector's errors.
    ellipse_rcnn  -- crop pots from Ellipse-RCNN's own predictions, using,
                      for each terrace, the checkpoint that held that terrace
                      out during training (mirrors optimize_ellipse_rcnn.py's
                      rescore(), so no terrace is ever scored by a model that
                      trained on it). Scores the full detect-then-segment
                      pipeline end to end.

Both modes route through the same crop -> SAM2 -> stitch -> InstanceMask ->
mean_nsd_masks pipeline, so their NSDResults are directly comparable to each
other and to mean_nsd_stardist/mean_nsd_ellipse.

torch/sam2/ellipse_rcnn/PIL imports are function-local (same convention as
optimize_ellipse_rcnn.py), so `import jc` never requires them.
"""

from pathlib import Path

import numpy as np

from .labels import Plant
from .parser import parse
from .split_images import split
from .stitch import Polygon, polygon_to_mask, stitch_predictions
from .prompts import ellipse_prompt, pick_mask
from .surface_metrics import (
    InstanceMask,
    NSDAccumulator,
    NSDResult,
    _to_instance_from_crop,
    mean_nsd_masks,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_CKPT_DIR = REPO / "ellipse-rcnn" / "checkpoints" / "opt_sweep"
DEFAULT_ANNOTATIONS = REPO / "annotations"
DEFAULT_DATA_IMAGES = REPO / "data" / "images"

# The input-resize transform (min_size/max_size) isn't stored in an
# Ellipse-RCNN checkpoint -- it's a constructor arg -- so it has to be
# recovered by config name at load time. Kept in sync BY NAME with
# optimize_ellipse_rcnn.CONFIGS; a config not listed here loads at the
# model's default (single-scale) resolution.
ELLIPSE_RCNN_TRANSFORMS = {
    "C3_single": {},
    "MS_256_512": {"min_size": (256, 384, 512), "max_size": 1024},
    "MS_256_512_els1": {"min_size": (256, 384, 512), "max_size": 1024},
}


# --------------------------------------------------------------------------- #
# Instance-mask adapters (SAM2 polygon / GT polygon -> InstanceMask)
# --------------------------------------------------------------------------- #
def polygon_to_instance(polygon: Polygon, shape: tuple[int, int]) -> InstanceMask:
    """Rasterize an (x, y) polygon tightly into an `InstanceMask` on `shape` = (H, W).

    Mirrors `surface_metrics._ellipse_to_instance`: compute the polygon's own
    bounding box first, rasterize only that window, then tighten -- so a
    stitched SAM2 hull or a GT plant polygon costs a small crop, never a
    dense (H, W) allocation.
    """
    H, W = int(shape[0]), int(shape[1])
    empty = InstanceMask(0, 0, np.zeros((0, 0), dtype=bool), (H, W))
    pts = np.asarray(polygon, dtype=np.float64)
    if pts.shape[0] < 3:
        return empty
    x0 = max(int(np.floor(pts[:, 0].min())), 0)
    y0 = max(int(np.floor(pts[:, 1].min())), 0)
    x1 = min(int(np.ceil(pts[:, 0].max())), W - 1)
    y1 = min(int(np.ceil(pts[:, 1].max())), H - 1)
    if x1 < x0 or y1 < y0:
        return empty
    window: tuple[int, int] = (y1 - y0 + 1, x1 - x0 + 1)
    crop: np.ndarray = polygon_to_mask(polygon, (x0, y0), window)
    return _to_instance_from_crop(y0, x0, crop, (H, W))


def vertices_to_instance(vertices, shape: tuple[int, int]) -> InstanceMask:
    """Same as `polygon_to_instance`, for a GT `Plant.abs_vertices` list.

    `eval_stitch.evaluate_stitched` already treats these vertices as a
    directly usable polygon (no hulling), so this does the same.
    """
    return polygon_to_instance([tuple(v) for v in vertices], shape)


# --------------------------------------------------------------------------- #
# Pot-prediction adapter (ellipse_rcnn mode)
# --------------------------------------------------------------------------- #
class PredPot:
    """Duck-types the `Pot` attributes `split()`/`stitch.py` read, for a
    predicted (not annotated) ellipse. Axis-aligned only -- see
    `ellipse_params_to_pots` for how a rotated prediction becomes this."""

    def __init__(
        self,
        x_center_abs: float,
        y_center_abs: float,
        x_radius_abs: float,
        y_radius_abs: float,
        original_width: int,
        original_height: int,
        score: float | None = None,
    ):
        self.x_center_abs = x_center_abs
        self.y_center_abs = y_center_abs
        self.x_radius_abs = x_radius_abs
        self.y_radius_abs = y_radius_abs
        self.original_width = original_width
        self.original_height = original_height
        self.score = score
        self.collection_id = None
        self.slot_id = None


def ellipse_params_to_pots(
    ellipse_params, scores, score_thresh: float, width: int, height: int
) -> list[PredPot]:
    """Filter Ellipse-RCNN's (a, b, cx, cy, theta) predictions by `score_thresh`
    and project each to its axis-aligned bounding ellipse -- the same
    half-extent formula `surface_metrics._ellipse_to_instance` uses to
    rasterize a rotated ellipse -- since `split()`/`ellipse_prompt` only
    understand axis-aligned (cx, cy, rx, ry) ellipses, the same convention
    the GT pot ellipses use (Label Studio has no rotation field for pots).
    """
    params = np.asarray(ellipse_params, dtype=np.float64).reshape(-1, 5)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    keep = scores >= score_thresh
    pots: list[PredPot] = []
    for a, b, cx, cy, theta in params[keep]:
        ct, st = np.cos(theta), np.sin(theta)
        rx = float(np.sqrt((a * ct) ** 2 + (b * st) ** 2))
        ry = float(np.sqrt((a * st) ** 2 + (b * ct) ** 2))
        pots.append(PredPot(float(cx), float(cy), rx, ry, width, height))
    return pots


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_sam2_predictor(
    checkpoint: str = "sam2/checkpoints/sam2.1_hiera_large.pt",
    model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
    device: str | None = None,
):
    """Build a SAM2ImagePredictor -- same setup as utils.ipynb's SAM2 cell."""
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return SAM2ImagePredictor(build_sam2(model_cfg, checkpoint, device=device))


def load_ellipse_rcnn_fold(
    config_name: str,
    terrace: int,
    ckpt_dir=DEFAULT_CKPT_DIR,
    device: str | None = None,
):
    """Load the checkpoint that held `terrace` out during training, for
    `config_name`. Same lookup `optimize_ellipse_rcnn.rescore` uses: newest
    *.ckpt under <ckpt_dir>/<config_name>/ST-<terrace>/, rebuilt with the
    matching min_size/max_size transform (see ELLIPSE_RCNN_TRANSFORMS)."""
    import torch
    from ellipse_rcnn.pl import EllipseRCNNModule

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fold_dir = Path(ckpt_dir) / config_name / f"ST-{terrace}"
    ckpts = sorted(fold_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint in {fold_dir}")
    if config_name not in ELLIPSE_RCNN_TRANSFORMS:
        print(
            f"[warn] {config_name!r} not in ELLIPSE_RCNN_TRANSFORMS -> using "
            f"default min_size/max_size; wrong if it was trained multi-scale"
        )
    transform_kwargs = ELLIPSE_RCNN_TRANSFORMS.get(config_name, {})
    model = EllipseRCNNModule(lr=1e-4, weight_decay=1e-4, num_classes=2, **transform_kwargs)
    state = torch.load(str(ckpts[-1]), map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state)
    return model.eval().to(device)


def predict_pots_ellipse_rcnn(model, image, score_thresh: float, device: str) -> list["PredPot"]:
    """Run `model` on one full-resolution RGB PIL image; return predicted
    pots above `score_thresh`, axis-aligned (see `ellipse_params_to_pots`)."""
    import torch
    import torchvision.transforms

    to_tensor = torchvision.transforms.ToTensor()
    tensor = to_tensor(image).to(device)
    with torch.no_grad():
        pred = model([tensor])[0]
    width, height = image.size
    return ellipse_params_to_pots(
        pred["ellipse_params"].cpu(), pred["scores"].cpu(), score_thresh, width, height
    )


# --------------------------------------------------------------------------- #
# Annotation loading
# --------------------------------------------------------------------------- #
def load_annotations(terraces_idx=(1, 2, 3, 4, 5, 6, 7), annotations_dir=DEFAULT_ANNOTATIONS) -> dict:
    """Parse every terrace's Label Studio export into
    {"ST-<n>": {file_name: {"plants": [...], "pots": [...], "points": [...]}}}.

    Same one-file-per-terrace assumption `optimize_ellipse_rcnn._annotation_files`
    relies on (each annotations/ST-<n>/ holds exactly one export json).
    """
    files: list[str] = []
    for idx in terraces_idx:
        files += [str(p) for p in sorted((Path(annotations_dir) / f"ST-{idx}").glob("*"))]
    return parse(files, list(terraces_idx))


# --------------------------------------------------------------------------- #
# Per-crop SAM2 inference
# --------------------------------------------------------------------------- #
def run_sam2_on_crops(
    predictor,
    crops: list,
    device: str,
    inner: float = 0.5,
    outer: float = 1.2,
    box_scale: float = 1.0,
) -> list[np.ndarray]:
    """One mask per crop, index-aligned with `crops` -- the ellipse_prompt ->
    predict -> pick_mask loop from utils.ipynb's SAM2 cell, extracted as-is."""
    import torch

    masks_out: list[np.ndarray] = []
    for crop in crops:
        point_coords, point_labels, box = ellipse_prompt(
            crop.ellipse,
            inner=inner,
            outer=outer,
            box_scale=box_scale,
            shape=(crop.image.height, crop.image.width),
        )
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            predictor.set_image(crop.image.convert("RGB"))
            masks, scores, _ = predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                multimask_output=True,
            )
        masks_out.append(masks[pick_mask(masks, scores, crop.ellipse)])
    return masks_out


def crop_and_segment(predictor, image_path, pots: list, box_size: int, device: str) -> list[Polygon | None]:
    """Crop `pots` from `image_path`, run SAM2 on each crop, stitch back into
    full-image polygons. `[]` immediately if there are no pots to crop."""
    if not pots:
        return []
    crops = split(image_path, pots, box_size=box_size)
    crop_masks = run_sam2_on_crops(predictor, crops, device)
    return stitch_predictions(crops, crop_masks)


def image_instance_masks(
    image_path, polygons: list[Polygon | None], plants: list[Plant]
) -> tuple[list[InstanceMask], list[InstanceMask]]:
    """(gt_masks, pred_masks) for one image, ready for `NSDAccumulator.add_image`."""
    from PIL import Image

    with Image.open(image_path) as im:
        shape: tuple[int, int] = (im.height, im.width)
    pred_masks = [polygon_to_instance(p, shape) for p in polygons if p is not None]
    gt_masks = [vertices_to_instance(plant.abs_vertices, shape) for plant in plants]
    return gt_masks, pred_masks


# --------------------------------------------------------------------------- #
# Per-image / per-terrace / dataset scoring
# --------------------------------------------------------------------------- #
def score_image(
    predictor, image_path, pots: list, plants: list[Plant], box_size: int, tau: float,
    device: str, iou_thresh: float = 0.5,
) -> NSDResult:
    """Score one image: crop `pots`, run SAM2, stitch, and NSD-score the
    stitched polygons against `plants`' annotated polygons. n=1 image; used
    directly for qualitative spot checks and internally by `score_terrace`.
    """
    polygons = crop_and_segment(predictor, image_path, pots, box_size, device)
    gt_masks, pred_masks = image_instance_masks(image_path, polygons, plants)
    return mean_nsd_masks([gt_masks], [pred_masks], tau, iou_thresh)


def score_terrace(
    mode: str,
    terrace: int,
    parsed: dict,
    predictor,
    tau: float,
    box_size: int,
    device: str,
    *,
    config_name: str = "MS_256_512",
    score_thresh: float = 0.7,
    ckpt_dir=DEFAULT_CKPT_DIR,
    ellipse_rcnn_model=None,
    iou_thresh: float = 0.5,
    max_images: int | None = None,
) -> NSDAccumulator:
    """Score every image of terrace ST-<terrace> into one NSDAccumulator.

    mode="gt"           -- crop from the annotated pot ellipses.
    mode="ellipse_rcnn" -- crop from Ellipse-RCNN's own predictions, using
                           the checkpoint that held this terrace out. Loaded
                           (and freed) once per call unless `ellipse_rcnn_model`
                           is passed in to reuse an already-loaded fold model.
    `max_images` caps how many of the terrace's images are scored -- for the
    box-size sweep, where the full dataset would be too slow to repeat per
    candidate.
    """
    if mode not in ("gt", "ellipse_rcnn"):
        raise ValueError(f"mode must be 'gt' or 'ellipse_rcnn', got {mode!r}")

    images: dict = parsed.get(f"ST-{terrace}", {})
    names = list(images)[:max_images] if max_images else list(images)

    model = ellipse_rcnn_model
    owns_model = mode == "ellipse_rcnn" and model is None
    if owns_model:
        model = load_ellipse_rcnn_fold(config_name, terrace, ckpt_dir, device)

    acc = NSDAccumulator(tau, iou_thresh)
    try:
        for name in names:
            print(name)
            objects = images[name]
            image_path = Path(DEFAULT_DATA_IMAGES) / f"ST-{terrace}" / name
            plants = objects["plants"]
            if mode == "gt":
                pots = objects["pots"]
            else:
                from PIL import Image

                with Image.open(image_path) as im:
                    pots = predict_pots_ellipse_rcnn(model, im.convert("RGB"), score_thresh, device)
            polygons = crop_and_segment(predictor, image_path, pots, box_size, device)
            gt_masks, pred_masks = image_instance_masks(image_path, polygons, plants)
            acc.add_image(gt_masks, pred_masks)
    finally:
        if owns_model:
            import gc

            import torch

            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
    return acc


def _prf(r: NSDResult) -> tuple[float, float, float]:
    """Detection precision/recall/F1 from an NSDResult's tp/fp/fn -- same
    formula optimize_ellipse_rcnn._prf uses."""
    p = r.tp / (r.tp + r.fp) if (r.tp + r.fp) else float("nan")
    rec = r.tp / (r.tp + r.fn) if (r.tp + r.fn) else float("nan")
    f1 = 2 * p * rec / (p + rec) if (p + rec) else float("nan")
    return p, rec, f1


def score_dataset(
    mode: str,
    terraces_idx,
    parsed: dict,
    predictor,
    tau: float,
    box_size: int,
    device: str,
    **kwargs,
):
    """Score every terrace in `terraces_idx` (leave-one-terrace-out for
    mode="ellipse_rcnn"). Returns (pooled NSDResult, per-terrace
    pandas.DataFrame with columns terrace, n_images, mean_nsd, nsd_std,
    mean_nsd_penalized, nsd_penalized_std, mean_assd, assd_std, tp, fp, fn,
    precision, recall, f1) -- the same shape `optimize_ellipse_rcnn._summarize`'s
    per-terrace table reports, plus the *_std columns (image-level standard
    deviation, ddof=1, NaN under 2 images -- see NSDResult's docstring).
    """
    import pandas as pd

    iou_thresh = kwargs.get("iou_thresh", 0.5)
    pooled = NSDAccumulator(tau, iou_thresh)
    rows = []
    for terrace in terraces_idx:
        print(terrace)
        terrace_acc = score_terrace(mode, terrace, parsed, predictor, tau, box_size, device, **kwargs)
        pooled.per_pair.extend(terrace_acc.per_pair)
        pooled.per_image.extend(terrace_acc.per_image)
        pooled.tp += terrace_acc.tp
        pooled.fp += terrace_acc.fp
        pooled.fn += terrace_acc.fn
        pooled.n_gt += terrace_acc.n_gt
        pooled.n_pred += terrace_acc.n_pred
        pooled.n_images += terrace_acc.n_images

        r = terrace_acc.result()
        p, rec, f1 = _prf(r)
        rows.append(
            dict(
                terrace=f"ST-{terrace}",
                n_images=r.n_images,
                mean_nsd=r.mean_nsd,
                nsd_std=r.nsd_std,
                mean_nsd_penalized=r.mean_nsd_penalized,
                nsd_penalized_std=r.nsd_penalized_std,
                mean_assd=r.mean_assd,
                assd_std=r.assd_std,
                tp=r.tp,
                fp=r.fp,
                fn=r.fn,
                precision=p,
                recall=rec,
                f1=f1,
            )
        )
    return pooled.result(), pd.DataFrame(rows)


def sweep_box_size(
    mode: str,
    box_sizes,
    terraces_idx,
    parsed: dict,
    predictor,
    tau: float,
    device: str,
    max_images_per_terrace: int = 1,
    **kwargs,
):
    """Pooled mean_nsd/mean_nsd_penalized at each candidate `box_size`, over
    up to `max_images_per_terrace` images per terrace (SAM2 inference is the
    bottleneck; capped so the sweep stays tractable). Sorted best-first by
    mean_nsd_penalized -- pick BOX_SIZE from the top row before running
    `score_dataset` uncapped for the headline numbers.
    """
    import pandas as pd

    rows = []
    print("aaaa")
    for box_size in box_sizes:
        print("Box size:", box_size)
        result, _ = score_dataset(
            mode, terraces_idx, parsed, predictor, tau, box_size, device,
            max_images=max_images_per_terrace, **kwargs,
        )
        rows.append(
            dict(
                box_size=box_size,
                n_images=result.n_images,
                mean_nsd=result.mean_nsd,
                nsd_std=result.nsd_std,
                mean_nsd_penalized=result.mean_nsd_penalized,
                nsd_penalized_std=result.nsd_penalized_std,
                mean_assd=result.mean_assd,
                assd_std=result.assd_std,
                tp=result.tp,
                fp=result.fp,
                fn=result.fn,
            )
        )
    return pd.DataFrame(rows).sort_values("mean_nsd_penalized", ascending=False).reset_index(drop=True)

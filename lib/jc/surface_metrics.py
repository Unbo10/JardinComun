"""
surface_metrics.py

Instance-level boundary-agreement metric (Normalized Surface Dice, "NSD")
shared by the StarDist and EllipseRCNN pipelines. The two have different
outputs:

    StarDist       -> integer label image, shape (H, W), one int id per instance
                      (this is exactly `Y_pred` / `Y_true` in eval_stardist_model.py)
    ellipse-rcnn   -> ellipse parameters, shape (N, 5) = [a, b, cx, cy, theta]
                      (the `ellipse_params` field of PredictionDict / TargetDict)

In consequence, two adapters are implemented to join the outputs in a single,
model-independent output shape, a 2D binary mask, and pipeline:

    1. match predicted instances to ground-truth instances (IoU, Hungarian);
    2. for each matched (gt, pred) pair, compute the Normalized Surface Dice
       at tolerance `tau` -- the fraction of the two object *boundaries* that
       lie within `tau` pixels of each other. Range [0, 1], higher = better;
    3. "Mean NSD" = average of that over all matched pairs.

Because it is instance-level, a merge (two seedlings predicted as one) or a
split is penalised through the matching step.

Companion metric
----------------
The same boundary machinery yields ASSD (Average Symmetric Surface Distance,
in pixels, lower = better) essentially for free, so it is returned alongside.
NSD is bounded and is the natural thing to hand to Optuna (maximize); ASSD is
a useful unbounded sanity check.

Choosing `tau`
--------------
`tau` is the boundary tolerance in pixels: how far a predicted outline may sit
from the true outline and still count as "on the surface". It is domain-
dependent and strongly affects the score, so it is a *required* argument -- no
silent default. Pick it from how much outline slop is acceptable for a
seedling/pot at your image resolution, and report the value you used.

Dependencies: numpy + scipy only (no torch, no skimage), so the module imports
in the StarDist (TensorFlow) venv as well. Ellipse params given as torch
tensors are accepted and converted transparently.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, find_objects
from scipy.optimize import linear_sum_assignment


#*Binary 2D instance masks
@dataclass(frozen=True)
class InstanceMask:
    """
    One instance stored as its tight bounding box plus a *cropped* boolean mask,
    instead of a full-resolution (H, W) array.

    A seedling covers ~1% of its image here, so the dense form wastes ~99% of
    every allocation: 1483 instances x ~6.1 Mpx = 9.3 GB of mostly-zeros for the
    ground truth alone, and the same again for the predictions. Cropping brings
    the whole dataset down to ~0.14 GB.

    The crop is *tight* (every bbox edge touches at least one True pixel), which
    is what makes this exact rather than approximate: `binary_erosion` uses
    border_value=0, so eroding the crop sees background just outside the bbox --
    precisely what eroding the full image sees. Boundary pixels, and therefore
    NSD/ASSD, are identical to the dense computation. See `_border`.

    Attributes
    ----------
    y0, x0 : int         top-left corner of the bbox in full-image coordinates
    crop   : np.ndarray  boolean (h, w) mask, tight to the instance
    shape  : tuple       (H, W) of the full image the instance came from
    """

    y0: int
    x0: int
    crop: np.ndarray
    shape: tuple

    @property
    def y1(self) -> int:
        return self.y0 + self.crop.shape[0]

    @property
    def x1(self) -> int:
        return self.x0 + self.crop.shape[1]

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.crop))

    def dense(self) -> np.ndarray:
        """Re-expand to a full (H, W) boolean array (debugging / visualisation)."""
        out = np.zeros(self.shape, dtype=bool)
        out[self.y0 : self.y1, self.x0 : self.x1] = self.crop
        return out


def _to_instance(m) -> InstanceMask:
    """
    Accept either an `InstanceMask` or a dense boolean array and return an
    `InstanceMask`, so every public entry point keeps working with either form.
    """
    if isinstance(m, InstanceMask):
        return m
    m = np.asarray(m, dtype=bool)
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        return InstanceMask(0, 0, np.zeros((0, 0), dtype=bool), m.shape)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return InstanceMask(y0, x0, np.ascontiguousarray(m[y0:y1, x0:x1]), m.shape)


def labels_to_masks(label_img) -> list[InstanceMask]:
    """
    StarDist adapter: integer label image (H, W) -> list of `InstanceMask`, one
    per non-zero label id (background 0 dropped). Empty labels are skipped, so
    the returned list has exactly one entry per present instance.

    Uses `scipy.ndimage.find_objects` to get every instance's bounding box in a
    single pass, rather than testing `label_img == inst_id` over the whole image
    once per instance.
    """
    label_img = np.asarray(label_img)
    if label_img.size == 0 or int(label_img.max()) == 0:
        return []

    shape = label_img.shape
    #*find_objects needs a signed int array; the cast is transient (freed below).
    slices = find_objects(label_img.astype(np.intp, copy=False))

    masks = []
    for inst_id, sl in enumerate(slices, start=1):
        if sl is None:  #*label id absent from the image
            continue
        crop = label_img[sl] == inst_id
        if crop.any():
            masks.append(InstanceMask(int(sl[0].start), int(sl[1].start), crop, shape))
    return masks


def _as_numpy(x) -> np.ndarray:
    """Accept a torch tensor or anything array-like and return an ndarray."""
    if hasattr(x, "detach"):  # torch.Tensor, without importing torch
        x = x.detach().cpu()
    return np.asarray(x)


def _ellipse_to_instance(a, b, cx, cy, theta, shape) -> InstanceMask:
    """
    Rasterize one ellipse straight into an `InstanceMask` (bbox + crop). The
    ellipse's bounding box is already computed here to keep rasterization cheap,
    so the cropped form costs nothing extra -- it just skips re-expanding the
    result onto a full (H, W) canvas.
    """
    H, W = int(shape[0]), int(shape[1])
    empty = InstanceMask(0, 0, np.zeros((0, 0), dtype=bool), (H, W))
    if a <= 0 or b <= 0:
        return empty

    ct, st = np.cos(theta), np.sin(theta)
    # Axis-aligned half-extents of the rotated ellipse (its bounding box).
    ex = np.sqrt((a * ct) ** 2 + (b * st) ** 2)
    ey = np.sqrt((a * st) ** 2 + (b * ct) ** 2)
    x0 = max(int(np.floor(cx - ex)), 0)
    x1 = min(int(np.ceil(cx + ex)), W - 1)
    y0 = max(int(np.floor(cy - ey)), 0)
    y1 = min(int(np.ceil(cy + ey)), H - 1)
    if x1 < x0 or y1 < y0:
        return empty  # ellipse lies entirely off-image

    ys, xs = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
    dx = xs - cx
    dy = ys - cy
    # Rotate the query points into the ellipse's own frame.
    xr = dx * ct + dy * st
    yr = -dx * st + dy * ct
    inside = (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
    #*Clipping at the image border can leave slack rows/cols; _to_instance
    #*re-tightens so the bbox invariant (every edge touched) always holds.
    return _to_instance_from_crop(y0, x0, inside, (H, W))


def _to_instance_from_crop(y0, x0, crop, shape) -> InstanceMask:
    """Tighten an already-cropped boolean block to its true bbox."""
    ys, xs = np.nonzero(crop)
    if ys.size == 0:
        return InstanceMask(0, 0, np.zeros((0, 0), dtype=bool), shape)
    a0, a1 = int(ys.min()), int(ys.max()) + 1
    b0, b1 = int(xs.min()), int(xs.max()) + 1
    return InstanceMask(
        y0 + a0, x0 + b0, np.ascontiguousarray(crop[a0:a1, b0:b1]), shape
    )


def ellipse_to_mask(a, b, cx, cy, theta, shape) -> np.ndarray:
    """
    Rasterize a single ellipse into a dense boolean mask of `shape` = (H, W).

    Convention matches ellipse-rcnn's own renderer (viz.plot_ellipses via
    matplotlib EllipseCollection): `a` is the semi-axis along +x at theta=0,
    `b` the semi-axis along +y, and `theta` rotates counter-clockwise (radians).

    Kept dense for visualisation/debugging. The metric path uses
    `ellipses_to_masks`, which returns the cropped `InstanceMask` form instead.
    """
    return _ellipse_to_instance(a, b, cx, cy, theta, shape).dense()


def ellipses_to_masks(ellipse_params, shape) -> list[InstanceMask]:
    """
    ellipse-rcnn adapter: ellipse params (N, 5) = [a, b, cx, cy, theta]
    -> list of N `InstanceMask` (bbox + cropped boolean mask) on a canvas of
    `shape` = (H, W).

    `ellipse_params` may be a torch tensor (e.g. pred["ellipse_params"] or
    target["ellipse_params"]) or any array-like; it is converted transparently.
    """
    params = _as_numpy(ellipse_params).reshape(-1, 5)
    return [
        _ellipse_to_instance(a, b, cx, cy, theta, shape)
        for a, b, cx, cy, theta in params
    ]


#*Boundary metrics and helpers
def _border(mask: np.ndarray) -> np.ndarray:
    """
    Inner boundary pixels of a binary mask (mask minus its erosion).

    Note
    ----
    A mask's erosion are all the pixels whose neighbors are not part of the
    background pixels, i.e., it is the mask's interior.

    Applied to a *tight* crop this equals the dense-image result exactly:
    `binary_erosion` defaults to border_value=0, so a pixel on the crop edge is
    eroded because it "sees" background just outside -- and by tightness there
    genuinely is background there in the full image too.
    """
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    return mask & ~binary_erosion(mask)


def surface_distances(mask_gt, mask_pred, spacing: float = 1.0):
    """
    Distances (in pixels, scaled by `spacing`) from every surface pixel of one
    mask to the nearest surface pixel of the other, in both directions.

    Accepts `InstanceMask` or dense boolean arrays. The two boundaries are laid
    out in the smallest frame containing both bounding boxes rather than on the
    full image: every pixel of the opposing boundary is inside that frame, so
    each nearest-neighbour distance is exact, while the EDT runs over a few
    hundred pixels instead of several million.

    Returns (d_gt_to_pred, d_pred_to_gt), two 1-D arrays. Empty if a mask has
    no surface (empty mask).
    """
    g = _to_instance(mask_gt)
    p = _to_instance(mask_pred)
    b_gt_crop = _border(g.crop)
    b_pred_crop = _border(p.crop)
    if not b_gt_crop.any() or not b_pred_crop.any():
        return np.array([]), np.array([])

    #*Common frame = union of the two bounding boxes.
    y0, x0 = min(g.y0, p.y0), min(g.x0, p.x0)
    y1, x1 = max(g.y1, p.y1), max(g.x1, p.x1)
    b_gt = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    b_pred = np.zeros_like(b_gt)
    b_gt[g.y0 - y0 : g.y1 - y0, g.x0 - x0 : g.x1 - x0] = b_gt_crop
    b_pred[p.y0 - y0 : p.y1 - y0, p.x0 - x0 : p.x1 - x0] = b_pred_crop

    # distance_transform_edt gives, at each pixel, the distance to the nearest
    # *zero*; feed it the complement of a border so it measures distance-to-border.
    dt_to_pred = distance_transform_edt(~b_pred, sampling=spacing)
    dt_to_gt = distance_transform_edt(~b_gt, sampling=spacing)
    return dt_to_pred[b_gt], dt_to_gt[b_pred]


def normalized_surface_dice(
    mask_gt: np.ndarray, mask_pred: np.ndarray, tau: float, spacing: float = 1.0
) -> float:
    """
    Normalized Surface Dice at tolerance `tau` for one gt/pred mask pair.

    Fraction of both boundaries lying within `tau` of the other boundary:
        NSD = (#{gt surf. within tau of pred} + #{pred surf. within tau of gt})
              / (#gt surf. + #pred surf.)
    In [0, 1], 1.0 = boundaries coincide within tolerance everywhere.
    Returns 0.0 if either mask is empty (no boundary agreement possible).
    """
    d_gt, d_pred = surface_distances(mask_gt, mask_pred, spacing)
    total = d_gt.size + d_pred.size
    if total == 0:
        return 0.0
    within = int((d_gt <= tau).sum() + (d_pred <= tau).sum())
    return within / total


def average_symmetric_surface_distance(
    mask_gt: np.ndarray, mask_pred: np.ndarray, spacing: float = 1.0
) -> float:
    """
    ASSD for one gt/pred mask pair: mean distance between the two boundaries,
    averaged symmetrically over both. In pixels (scaled by `spacing`), lower =
    better. NaN if either mask is empty.
    """
    d_gt, d_pred = surface_distances(mask_gt, mask_pred, spacing)
    total = d_gt.size + d_pred.size
    if total == 0:
        return float("nan")
    return float((d_gt.sum() + d_pred.sum()) / total)


# --------------------------------------------------------------------------- #
# Instance matching
# --------------------------------------------------------------------------- #
def mask_iou(a, b) -> float:
    """
    Intersection-over-union of two instances (`InstanceMask` or dense arrays).

    Disjoint bounding boxes short-circuit to 0.0 -- which is the common case in
    the O(n_gt x n_pred) matching loop -- and otherwise only the overlapping
    block of the two crops is intersected.
    """
    ia, ib = _to_instance(a), _to_instance(b)
    area_a, area_b = ia.area, ib.area
    if area_a == 0 or area_b == 0:
        return 0.0

    y0, y1 = max(ia.y0, ib.y0), min(ia.y1, ib.y1)
    x0, x1 = max(ia.x0, ib.x0), min(ia.x1, ib.x1)
    if y0 >= y1 or x0 >= x1:
        return 0.0  #*bounding boxes don't overlap -> no intersection

    sub_a = ia.crop[y0 - ia.y0 : y1 - ia.y0, x0 - ia.x0 : x1 - ia.x0]
    sub_b = ib.crop[y0 - ib.y0 : y1 - ib.y0, x0 - ib.x0 : x1 - ib.x0]
    inter = int(np.count_nonzero(sub_a & sub_b))
    if inter == 0:
        return 0.0
    return float(inter / (area_a + area_b - inter))


def match_instances(masks_gt, masks_pred, iou_thresh: float = 0.5):
    """
    One-to-one match predicted instances to ground-truth instances by IoU,
    using the Hungarian algorithm (optimal assignment, same criterion StarDist's
    `matching_dataset` uses), then keep only pairs with IoU >= `iou_thresh`.

    Returns
    -------
    matches : list[tuple[int, int, float]]
        (gt_index, pred_index, iou) for each accepted pair.
    unmatched_gt : list[int]      # false negatives (missed instances)
    unmatched_pred : list[int]    # false positives (spurious instances)
    """
    n_gt, n_pred = len(masks_gt), len(masks_pred)
    if n_gt == 0 or n_pred == 0:
        return [], list(range(n_gt)), list(range(n_pred))

    iou = np.zeros((n_gt, n_pred), dtype=np.float64)
    for i, g in enumerate(masks_gt):
        for j, p in enumerate(masks_pred):
            iou[i, j] = mask_iou(g, p)

    gt_idx, pred_idx = linear_sum_assignment(-iou)  # maximize total IoU
    matches, matched_gt, matched_pred = [], set(), set()
    for i, j in zip(gt_idx, pred_idx):
        if iou[i, j] >= iou_thresh:
            matches.append((int(i), int(j), float(iou[i, j])))
            matched_gt.add(int(i))
            matched_pred.add(int(j))

    unmatched_gt = [i for i in range(n_gt) if i not in matched_gt]
    unmatched_pred = [j for j in range(n_pred) if j not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


# --------------------------------------------------------------------------- #
# Aggregated result
# --------------------------------------------------------------------------- #
@dataclass
class NSDResult:
    """
    Aggregated instance-level surface metrics over one or many images.

    Attributes
    ----------
    mean_nsd : float
        Mean Normalized Surface Dice over matched pairs (the headline number;
        higher = better, in [0, 1]). NaN if there were no matched pairs.
    mean_nsd_penalized : float
        Same, but every unmatched instance (FP or FN) contributes NSD = 0. This
        folds detection errors into the boundary score, so a model that simply
        skips hard instances can't win. Often the more honest target for HPO.
    mean_assd : float
        Mean ASSD over matched pairs (pixels, lower = better).
    tp, fp, fn : int
        Matched pairs / false positives / false negatives, pooled over images.
    n_gt, n_pred : int
        Total ground-truth and predicted instances.
    tau, iou_thresh : float
        The tolerance and matching threshold used (echoed for provenance).
    per_pair : list[dict]
        Per-matched-pair records: image index, gt/pred indices, iou, nsd, assd.
    n_images : int
        Number of images scored (i.e. `add_image`/`add_labels` calls).
    nsd_std, nsd_penalized_std, assd_std : float
        Sample standard deviation (ddof=1) of each image's own mean_nsd /
        nsd_penalized / mean_assd, i.e. how much the score varies *from one
        test image to the next* -- as opposed to mean_nsd etc., which are
        micro-averages pooled over matched pairs. NaN if fewer than 2 images
        have a defined value for that metric (mean_nsd is undefined -- NaN --
        for an image with no matched pairs at all; nsd_penalized is defined
        as soon as an image contributes any GT or prediction).
    per_image : list[dict]
        Per-image records: image index, n_gt, n_pred, tp/fp/fn, mean_nsd,
        mean_assd, nsd_penalized.
    """

    mean_nsd: float
    mean_nsd_penalized: float
    mean_assd: float
    tp: int
    fp: int
    fn: int
    n_gt: int
    n_pred: int
    tau: float
    iou_thresh: float
    per_pair: list = field(default_factory=list, repr=False)
    n_images: int = 0
    nsd_std: float = float("nan")
    nsd_penalized_std: float = float("nan")
    assd_std: float = float("nan")
    per_image: list = field(default_factory=list, repr=False)


def _image_level_std(per_image, key) -> float:
    vals = np.array([r[key] for r in per_image], dtype=float)
    vals = vals[~np.isnan(vals)]
    return float(np.std(vals, ddof=1)) if vals.size > 1 else float("nan")


def _aggregate(per_pair, per_image, n_gt, n_pred, tp, fp, fn, tau, iou_thresh) -> NSDResult:
    nsds = np.array([r["nsd"] for r in per_pair], dtype=float)
    assds = np.array([r["assd"] for r in per_pair], dtype=float)
    mean_nsd = float(np.nanmean(nsds)) if nsds.size else float("nan")
    mean_assd = float(np.nanmean(assds)) if assds.size else float("nan")
    # Penalized mean: matched pairs keep their NSD, every FP and FN counts as 0.
    denom = tp + fp + fn
    mean_nsd_penalized = float(nsds.sum() / denom) if denom else float("nan")
    return NSDResult(
        mean_nsd=mean_nsd,
        mean_nsd_penalized=mean_nsd_penalized,
        mean_assd=mean_assd,
        tp=tp,
        fp=fp,
        fn=fn,
        n_gt=n_gt,
        n_pred=n_pred,
        tau=tau,
        iou_thresh=iou_thresh,
        per_pair=per_pair,
        n_images=len(per_image),
        nsd_std=_image_level_std(per_image, "mean_nsd"),
        nsd_penalized_std=_image_level_std(per_image, "nsd_penalized"),
        assd_std=_image_level_std(per_image, "mean_assd"),
        per_image=per_image,
    )


class NSDAccumulator:
    """
    Streaming accumulator for instance-level Mean NSD: feed it one image at a
    time and it keeps only the per-matched-pair scalars, never a dataset-wide
    pile of masks.

    This matters because matching is strictly *within* an image -- see
    `mean_nsd_masks`, which matches `g_masks` against `p_masks` per image and
    only pools the resulting records. Nothing in the metric is computed across
    images, so scoring incrementally is bit-identical to materializing every
    image's masks first, at a fraction of the peak memory.

    Usage (e.g. one Optuna trial with K cross-validation folds):

        acc = NSDAccumulator(tau=20.0)
        for fold in folds:
            Y_pred, _ = fit_and_predict(fold)
            for y_true, y_pred in zip(fold.Y_val, Y_pred):
                acc.add_labels(y_true, y_pred)
            del Y_pred                       # fold's predictions are done with
        res = acc.result()
    """

    def __init__(self, tau: float, iou_thresh: float = 0.5, spacing: float = 1.0):
        self.tau = tau
        self.iou_thresh = iou_thresh
        self.spacing = spacing
        self.per_pair: list[dict] = []
        self.per_image: list[dict] = []
        self.tp = self.fp = self.fn = 0
        self.n_gt = self.n_pred = 0
        self.n_images = 0

    def add_image(self, masks_gt, masks_pred) -> None:
        """Score one image from its two lists of instance masks."""
        img_i = self.n_images
        self.n_images += 1
        self.n_gt += len(masks_gt)
        self.n_pred += len(masks_pred)

        matches, unm_gt, unm_pred = match_instances(
            masks_gt, masks_pred, self.iou_thresh
        )
        self.tp += len(matches)
        self.fn += len(unm_gt)
        self.fp += len(unm_pred)
        image_nsds, image_assds = [], []
        for gi, pj, iou in matches:
            g, p = masks_gt[gi], masks_pred[pj]
            nsd = normalized_surface_dice(g, p, self.tau, self.spacing)
            assd = average_symmetric_surface_distance(g, p, self.spacing)
            image_nsds.append(nsd)
            image_assds.append(assd)
            self.per_pair.append(
                {
                    "image": img_i,
                    "gt": gi,
                    "pred": pj,
                    "iou": iou,
                    "nsd": nsd,
                    "assd": assd,
                }
            )

        img_tp, img_fp, img_fn = len(matches), len(unm_pred), len(unm_gt)
        img_denom = img_tp + img_fp + img_fn
        self.per_image.append(
            {
                "image": img_i,
                "n_gt": len(masks_gt),
                "n_pred": len(masks_pred),
                "tp": img_tp,
                "fp": img_fp,
                "fn": img_fn,
                "mean_nsd": float(np.nanmean(image_nsds)) if image_nsds else float("nan"),
                "mean_assd": float(np.nanmean(image_assds)) if image_assds else float("nan"),
                "nsd_penalized": float(sum(image_nsds) / img_denom) if img_denom else float("nan"),
            }
        )

    def add_labels(self, y_true, y_pred) -> None:
        """Score one image from a pair of StarDist integer label images."""
        self.add_image(labels_to_masks(y_true), labels_to_masks(y_pred))

    def result(self) -> NSDResult:
        return _aggregate(
            self.per_pair,
            self.per_image,
            self.n_gt,
            self.n_pred,
            self.tp,
            self.fp,
            self.fn,
            self.tau,
            self.iou_thresh,
        )


def mean_nsd_masks(
    masks_gt_per_image,
    masks_pred_per_image,
    tau: float,
    iou_thresh: float = 0.5,
    spacing: float = 1.0,
) -> NSDResult:
    """
    Core routine: instance-level Mean NSD over a dataset already reduced to
    binary masks. Both arguments are lists (one entry per image), each entry a
    list of instance masks. Matched pairs are pooled across all images
    (micro-average), which is the single scalar an HPO objective wants.

    Both lists must already be in memory. To avoid that, use `NSDAccumulator`
    directly and feed it image by image.
    """
    if len(masks_gt_per_image) != len(masks_pred_per_image):
        raise ValueError(
            f"gt/pred image counts differ: {len(masks_gt_per_image)} vs "
            f"{len(masks_pred_per_image)}"
        )

    acc = NSDAccumulator(tau, iou_thresh, spacing)
    for g_masks, p_masks in zip(masks_gt_per_image, masks_pred_per_image):
        acc.add_image(g_masks, p_masks)
    return acc.result()


# --------------------------------------------------------------------------- #
# Pipeline-facing wrappers
# --------------------------------------------------------------------------- #
def mean_nsd_stardist(
    Y_true, Y_pred, tau: float, iou_thresh: float = 0.5, spacing: float = 1.0
) -> NSDResult:
    """
    StarDist entry point. `Y_true` / `Y_pred` are lists of integer label images
    -- exactly what eval_stardist_model.eval_model() already produces
    (results.Y_true, results.Y_pred). Drop-in:

        from jc.eval_stardist_model import eval_model
        from jc.surface_metrics import mean_nsd_stardist

        res = eval_model(model_path, imgs, masks, show=False, plot=False,
                         qualitative=False)
        nsd = mean_nsd_stardist(res.Y_true, res.Y_pred, tau=3.0)
        nsd.mean_nsd            # -> hand this to Optuna (maximize)

    Images are expanded to masks and scored one at a time, so peak memory is set
    by the single largest image rather than by the dataset.
    """
    if len(Y_true) != len(Y_pred):
        raise ValueError(f"gt/pred image counts differ: {len(Y_true)} vs {len(Y_pred)}")

    acc = NSDAccumulator(tau, iou_thresh, spacing)
    for y_true, y_pred in zip(Y_true, Y_pred):
        acc.add_labels(y_true, y_pred)
    return acc.result()


def mean_nsd_ellipse(
    targets,
    predictions,
    shapes,
    tau: float,
    iou_thresh: float = 0.5,
    spacing: float = 1.0,
    score_thresh: float | None = None,
) -> NSDResult:
    """
    ellipse-rcnn entry point. Consumes the model's native dicts directly:

        targets     : list of TargetDict     (uses target["ellipse_params"])
        predictions : list of PredictionDict  (uses pred["ellipse_params"],
                                                and pred["scores"] if filtering)
        shapes      : list of (H, W) for each image, so ellipses rasterize onto
                      the right canvas (use the input image's own H, W).

    All three lists are image-aligned and equal length. `score_thresh`, if set,
    drops predicted ellipses whose score is below it before matching.

    Example (in a Lightning validation_step / a post-training eval loop):

        preds = model(images)                     # list[PredictionDict]
        shapes = [tuple(img.shape[-2:]) for img in images]
        nsd = mean_nsd_ellipse(targets, preds, shapes, tau=3.0, score_thresh=0.5)
        nsd.mean_nsd_penalized     # detection-aware target for Optuna
    """
    if not (len(targets) == len(predictions) == len(shapes)):
        raise ValueError(
            f"targets/predictions/shapes lengths differ: "
            f"{len(targets)}, {len(predictions)}, {len(shapes)}"
        )

    acc = NSDAccumulator(tau, iou_thresh, spacing)
    for tgt, pred, shape in zip(targets, predictions, shapes):
        params = _as_numpy(pred["ellipse_params"]).reshape(-1, 5)
        if score_thresh is not None and "scores" in pred:
            scores = _as_numpy(pred["scores"]).reshape(-1)
            params = params[scores >= score_thresh]
        acc.add_image(
            ellipses_to_masks(tgt["ellipse_params"], shape),
            ellipses_to_masks(params, shape),
        )
    return acc.result()


# --------------------------------------------------------------------------- #
# tau calibration
# --------------------------------------------------------------------------- #
def tau_report(
    Y_true,
    Y_pred,
    taus=(1, 2, 3, 5, 8),
    iou_thresh: float = 0.5,
    spacing: float = 1.0,
    plot: bool = True,
):
    """
    Help pick the boundary tolerance `tau` before running an NSD-targeted HPO.

    Given the predictions of an *already-trained* model (StarDist label images,
    same format as `mean_nsd_stardist`), this:
      1. matches predicted <-> GT instances (IoU / Hungarian, `iou_thresh`);
      2. pools the surface distances of all *matched* pairs -- i.e. how far a
         correct prediction's boundary actually sits from the truth;
      3. reports NSD (`mean_nsd` and `mean_nsd_penalized`) at each candidate
         `tau`, plus percentiles of the pooled surface-distance distribution.

    Read `tau` off the distribution: pick a value near the ~90-95th percentile of
    a good model's matched-pair surface distances -- large enough to absorb
    genuine boundary jitter, small enough to still discriminate a bad outline.

    Surface distances for every matched pair are computed once and reused across
    all `taus` (no repeated EDT), so passing many candidate taus is cheap.

    Returns
    -------
    pandas.DataFrame with one row per tau:
        tau, mean_nsd, mean_nsd_penalized, tp, fp, fn
    plus, echoed on every row for convenience,
        dist_p50, dist_p90, dist_p95  (pooled matched-pair surface distances, px)
    """
    import pandas as pd

    # Pool per-matched-pair boundary distances once; also tally FP/FN.
    # Masks are built per image and dropped again, so only the (small) distance
    # arrays accumulate.
    pair_dists = []  # list of (d_gt, d_pred) arrays per matched pair
    tp = fp = fn = 0
    for y_true, y_pred in zip(Y_true, Y_pred):
        g_masks, p_masks = labels_to_masks(y_true), labels_to_masks(y_pred)
        matches, unm_gt, unm_pred = match_instances(g_masks, p_masks, iou_thresh)
        tp += len(matches)
        fn += len(unm_gt)
        fp += len(unm_pred)
        for gi, pj, _ in matches:
            d_gt, d_pred = surface_distances(g_masks[gi], p_masks[pj], spacing)
            pair_dists.append((d_gt, d_pred))

    all_dists = (
        np.concatenate([np.concatenate([dg, dp]) for dg, dp in pair_dists])
        if pair_dists
        else np.array([])
    )
    p50, p90, p95 = (
        tuple(np.percentile(all_dists, [50, 90, 95]))
        if all_dists.size
        else (float("nan"),) * 3
    )

    rows = []
    denom = tp + fp + fn
    for tau in taus:
        # Per-pair NSD at this tau, straight from the pooled distances.
        per_pair_nsd = [
            (int((dg <= tau).sum()) + int((dp <= tau).sum())) / (dg.size + dp.size)
            for dg, dp in pair_dists
            if (dg.size + dp.size) > 0
        ]
        nsd_sum = float(np.sum(per_pair_nsd))
        rows.append(
            {
                "tau": tau,
                "mean_nsd": (nsd_sum / len(per_pair_nsd)) if per_pair_nsd else float("nan"),
                "mean_nsd_penalized": (nsd_sum / denom) if denom else float("nan"),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "dist_p50": p50,
                "dist_p90": p90,
                "dist_p95": p95,
            }
        )
    df = pd.DataFrame(rows)

    if plot and all_dists.size:
        _plot_tau_report(all_dists, df)
    return df


def _plot_tau_report(all_dists, df):
    """CDF of matched-pair surface distances + NSD-vs-tau curves."""
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    xs = np.sort(all_dists)
    cdf = np.arange(1, xs.size + 1) / xs.size
    ax1.plot(xs, cdf, lw=2)
    for q, style in ((0.9, "--"), (0.95, ":")):
        xq = np.percentile(all_dists, q * 100)
        ax1.axvline(xq, color="gray", ls=style, lw=1, label=f"p{int(q*100)}={xq:.1f}px")
    ax1.set_xlabel("matched-pair surface distance (px)")
    ax1.set_ylabel("cumulative fraction of boundary pixels")
    ax1.set_title("How far correct predictions' boundaries sit from truth")
    ax1.set_ylim(0, 1.02)
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.plot(df["tau"], df["mean_nsd"], ".-", lw=2, label="mean_nsd")
    ax2.plot(df["tau"], df["mean_nsd_penalized"], ".-", lw=2, label="mean_nsd_penalized")
    ax2.set_xlabel("tau (px)")
    ax2.set_ylabel("NSD")
    ax2.set_title("NSD vs tolerance")
    ax2.set_ylim(0, 1.02)
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.show()

"""
Importable evaluation for a trained StarDist2D model:
    ```
    from eval_model import eval_model

    results = eval_model(
        "models/plantas_finetune_he",
        "data/block5/images",
        "data/block5/masks",
        bootstrap=True,
    )
    results.metrics_df      # pandas DataFrame of metrics by IoU threshold
    results.f1_ci           # (point, lo, hi) if bootstrap=True, else None
    ```

When called inside a notebook it renders the metrics table and plots inline.
When `out_dir` is given it also writes CSV + JSON (optional; off by default).

Model folder layout expected (what StarDist itself writes out, whether trained
from scratch or fine-tuned):
    <model_path>/config.json, thresholds.json, weights_best.h5
"""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from csbdeep.utils import normalize
from skimage.morphology import convex_hull_image
from stardist.models import StarDist2D
from stardist.matching import matching_dataset


@dataclass
class EvalResults:
    rows: list #*list of per-threshold metric dicts
    names: list #*image stems, aligned with predictions
    Y_true: list = field(repr=False)
    Y_pred: list = field(repr=False)
    f1_ci: tuple = None #*(point, lo, hi) if bootstrap ran, else None

    @property
    def metrics_df(self):
        """Metrics-by-threshold as a pandas DataFrame (lazy import)."""
        import pandas as pd
        return pd.DataFrame(self.rows)


def load_model_from_path(model_path):
    """
    Load an already-trained StarDist2D model from a folder. `model_path` is a
    single path like 'models/plantas_finetune_he'; StarDist splits a location
    into (basedir, name).
    """
    model_path = Path(model_path)
    basedir, name = model_path.parent, model_path.name
    #*config=None but basedir not None means all the necessary files will be
    #*from the dir loaded
    model = StarDist2D(None, name=name, basedir=str(basedir))
    print(f"Loaded model '{name}' from '{basedir}'")

    #*read thresholds.json just to check whether there are any thresholds
    thresh_path = model_path / "thresholds.json"
    if thresh_path.exists():
        t = json.loads(thresh_path.read_text())
        print(f"  prob_thresh={t.get('prob_thresh')}  nms_thresh={t.get('nms_thresh')}")
    else:
        print("  WARNING: no thresholds.json found -- model may be using "
              "un-calibrated defaults (run optimize_thresholds first)")
    return model


def load_paired_data(images_dir, masks_dir):
    """Load matched image/mask .tif pairs, percentile-normalizing each image."""
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)
    axis_norm = (0, 1)#*per-channel percentile normalization, same as training

    X, Y_true, names = [], [], []
    for img_path in sorted(images_dir.glob("*.tif")):
        mask_path = masks_dir / img_path.name
        if not mask_path.exists():
            print(f"WARNING: no ground-truth mask for {img_path.name}, skipping")
            continue
        img = tifffile.imread(img_path).astype(np.float32)
        X.append(normalize(img, 1, 99.8, axis=axis_norm))
        Y_true.append(tifffile.imread(mask_path))
        names.append(img_path.stem)
    return X, Y_true, names


def _auto_n_tiles(shape, tile_size=512):
    """
    Splits an image into roughly `tile_size`-sized tiles along its spatial
    axes (H, W), leaving any channel axis un-split. Used when the caller
    doesn't pass an explicit n_tiles, so a full-resolution image doesn't get
    fed through the network in one shot (which is what a training patch size
    of e.g. 512x512 is meant to bound memory-wise).
    """
    h, w = shape[0], shape[1]
    tiles = [math.ceil(h / tile_size), math.ceil(w / tile_size)]
    if len(shape) == 3:
        tiles.append(1)
    return tuple(tiles)


def predict_dataset(model, X, names, n_tiles=None):
    """
    n_tiles: pass e.g. (4, 4, 1) if a single image doesn't fit in GPU memory at
    once (StarDist tiles internally and stitches). None (default) = auto-tile
    each image individually based on its own shape (see _auto_n_tiles).

    Notes
    -----
    For images too large even
    tiled in CPU memory, use model.predict_instances_big(...) instead.

    Returns
    -------
    (Y_pred, failed_names) : predictions (zero-mask placeholder for any image
    that failed) and the list of names that failed -- the caller should
    exclude these from quantitative metrics, since a crash is not the same
    as the model genuinely predicting zero instances.
    """
    Y_pred, failed = [], []
    for x, name in zip(X, names):
        tiles = n_tiles if n_tiles is not None else _auto_n_tiles(x.shape)
        try:
            labels, _ = model.predict_instances(x, n_tiles=tiles)
        except Exception as e:
            print(f"WARNING: prediction failed on {name} (excluded from metrics): {e}")
            labels = np.zeros(x.shape[:2], dtype=np.uint16)
            failed.append(name)
        Y_pred.append(labels)
    return Y_pred, failed


def convex_hull_instances(label_img):
    """
    Replaces each instance in a predicted label image with its convex hull.
    Hulls of nearby/touching instances can legitimately overlap, so this
    can't be represented as a single-label raster (one label raster = one
    label per pixel) -- returns one boolean mask per instance instead
    (ordered by label id), for downstream geometry use where overlap is
    acceptable.
    """
    hulls = []
    for inst_id in range(1, int(label_img.max()) + 1):
        mask = label_img == inst_id
        if mask.any():
            hulls.append(convex_hull_image(mask))
    return hulls


def convex_hull_dataset(Y_pred):
    """convex_hull_instances applied over a list of label images."""
    return [convex_hull_instances(label_img) for label_img in Y_pred]


def report_at_thresholds(Y_true, Y_pred, thresholds):
    """
    Precision/recall/F1/mean-IoU/PQ from matching_dataset at each IoU threshold.
    Different from COCO's AP since it integrates a precision-recall curve over
    confidence.
    """
    rows = []
    for t in thresholds:
        stats = matching_dataset(Y_true, Y_pred, thresh=t, show_progress=False)
        rows.append({
            "iou_thresh": t,
            "precision": stats.precision,
            "recall": stats.recall,
            "f1": stats.f1,
            "mean_matched_score": stats.mean_matched_score,  # mean IoU of matched pairs
            "panoptic_quality": stats.panoptic_quality,
            "tp": stats.tp, "fp": stats.fp, "fn": stats.fn,
            "n_true": stats.n_true, "n_pred": stats.n_pred,
        })
    return rows


def bootstrap_ci(Y_true, Y_pred, thresh=0.5, metric="f1",
                 n_boot=1000, ci=0.95, seed=0):
    """Image-level bootstrap CI on a matching metric (resample images w/ replacement)."""
    rng = np.random.default_rng(seed)
    n = len(Y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = [Y_true[i] for i in idx]
        yp = [Y_pred[i] for i in idx]
        stats = matching_dataset(yt, yp, thresh=thresh, show_progress=False)
        values.append(getattr(stats, metric))
    values = np.array(values)
    lo, hi = np.percentile(values, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    point = matching_dataset(Y_true, Y_pred, thresh=thresh, show_progress=False)
    return getattr(point, metric), lo, hi


#***Notebook helpers***
def _in_notebook():
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except Exception:
        return False


def _show_table(df):
    if _in_notebook():
        from IPython.display import display
        display(df.round(3))
    else:
        print(df.round(3).to_string(index=False))


def _plot_sweep(df):
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for m in ("precision", "recall", "f1", "mean_matched_score", "panoptic_quality"):
        ax1.plot(df["iou_thresh"], df[m], ".-", lw=2, label=m)
    ax1.set_xlabel("IoU threshold"); ax1.set_ylabel("Metric value")
    ax1.set_ylim(0, 1.02); ax1.grid(alpha=0.3); ax1.legend()
    for m in ("tp", "fp", "fn"):
        ax2.plot(df["iou_thresh"], df[m], ".-", lw=2, label=m)
    ax2.set_xlabel("IoU threshold"); ax2.set_ylabel("Count")
    ax2.grid(alpha=0.3); ax2.legend()
    plt.tight_layout()
    plt.show()


def _plot_qualitative(X, Y_true, Y_pred, names, n_show=3):
    import matplotlib.pyplot as plt
    from stardist import random_label_cmap
    lbl_cmap = random_label_cmap()
    n_show = min(n_show, len(X))
    if n_show == 0:
        return
    fig, axes = plt.subplots(n_show, 3, figsize=(15, 5 * n_show), squeeze=False)
    for i in range(n_show):
        axes[i, 0].imshow(X[i]); axes[i, 0].set_title(f"{names[i]} -- image")
        axes[i, 1].imshow(Y_true[i], cmap=lbl_cmap)
        axes[i, 1].set_title(f"ground truth ({Y_true[i].max()} inst.)")
        axes[i, 2].imshow(Y_pred[i], cmap=lbl_cmap)
        axes[i, 2].set_title(f"prediction ({Y_pred[i].max()} inst.)")
        for ax in axes[i]:
            ax.axis("off")
    plt.tight_layout()
    plt.show()


def eval_model(model_path, images_dir, masks_dir,
                            n_tiles=None,
                            thresholds=None,
                            bootstrap=False,
                            show=True,
                            plot=True,
                            qualitative=True,
                            out_dir=None):
    """
    Evaluate a trained StarDist model on a held-out image/mask split.

    Parameters
    ----------
    model_path : str | Path
        Folder containing config.json / thresholds.json / weights_best.h5.
    images_dir, masks_dir : str | Path
        Held-out split; matched .tif files sharing the same filename stem.
    n_tiles : tuple | None
        Tiling for large images, e.g. (4, 4, 1), applied uniformly to every
        image. None (default) = auto-tile each image individually based on
        its own shape (see _auto_n_tiles) so full-resolution images don't
        get fed through the network in one (likely OOM-ing) shot.
    thresholds : iterable[float] | None
        IoU thresholds to report at. Default: 0.50..0.95 step 0.05 (+ 0.75).
    bootstrap : bool
        If True, also compute a 95% image-level bootstrap CI on F1 @ IoU 0.5.
    show, plot, qualitative : bool
        Toggle the inline table, the sweep plot, and the GT-vs-pred image grid.
    out_dir : str | Path | None
        If given (optional -- off by default), write metrics CSV + JSON there.

    Returns
    -------
    EvalResults
        .rows, .metrics_df, .names, .Y_true, .Y_pred, .f1_ci
    """
    if thresholds is None:
        thresholds = sorted(set([0.5, 0.75] + list(np.round(np.arange(0.5, 1.0, 0.05), 2))))

    model = load_model_from_path(model_path)
    X, Y_true, names = load_paired_data(images_dir, masks_dir)
    print(f"Evaluating on {len(X)} images")
    Y_pred, failed = predict_dataset(model, X, names, n_tiles=n_tiles)

    if failed:
        print(f"WARNING: {len(failed)}/{len(X)} image(s) failed to predict "
              f"(see warnings above) and are excluded from the metrics below: {failed}")

    ok = [i for i, name in enumerate(names) if name not in failed]
    X_ok = [X[i] for i in ok]
    Y_true_ok = [Y_true[i] for i in ok]
    Y_pred_ok = [Y_pred[i] for i in ok]
    names_ok = [names[i] for i in ok]

    rows = report_at_thresholds(Y_true_ok, Y_pred_ok, thresholds)
    results = EvalResults(rows=rows, names=names_ok, Y_true=Y_true_ok, Y_pred=Y_pred_ok)

    if show:
        _show_table(results.metrics_df)
    if plot:
        _plot_sweep(results.metrics_df)
    if qualitative:
        _plot_qualitative(X_ok, Y_true_ok, Y_pred_ok, names_ok)

    if bootstrap:
        point, lo, hi = bootstrap_ci(Y_true_ok, Y_pred_ok, thresh=0.5, metric="f1")
        results.f1_ci = (point, lo, hi)
        print(f"F1 @ IoU 0.5 = {point:.3f}  "
              f"(95% bootstrap CI: [{lo:.3f}, {hi:.3f}], over {len(X_ok)} images)")

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / "metrics_by_threshold.csv"
        json_path = out_dir / "metrics_by_threshold.json"
        results.metrics_df.to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(rows, indent=2))
        print(f"Saved: {csv_path}")
        print(f"Saved: {json_path}")
        # clickable download links when in a notebook
        if _in_notebook():
            from IPython.display import display, FileLink
            display(FileLink(str(csv_path)))
            display(FileLink(str(json_path)))

    return results


def _main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model_path")
    p.add_argument("images_dir")
    p.add_argument("masks_dir")
    p.add_argument("--n-tiles", type=int, nargs="+", default=None)
    p.add_argument("--bootstrap", action="store_true")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--no-plot", action="store_true",
                   help="skip plots (useful when running headless)")
    args = p.parse_args()

    eval_model(
        args.model_path, args.images_dir, args.masks_dir,
        n_tiles=tuple(args.n_tiles) if args.n_tiles else None,
        bootstrap=args.bootstrap,
        plot=not args.no_plot,
        qualitative=not args.no_plot,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    _main()
"""
optimize_ellipse_rcnn.py

Two tools for the EllipseRCNN (pot) model, in one runnable script:

  check  -- quick annotation sanity check: flags pots with implausible radii,
            aspect ratios, or centers, so corrupted labels are caught BEFORE
            they tweak the model the wrong way.
  sweep  -- manual hyperparameter sweep: fine-tunes from crater-rcnn under a
            fixed seed, varying `ellipse_loss_scale` (the boundary lever) + lr,
            and scores instance-level Normalized Surface Dice (NSD) on held-out
            terraces at a fixed tau.

Validation split (mirrors the StarDist HPO, so the two models are comparable):
  --cv off (default) -> hold out ONE whole terrace (--test-terrace, default 7)
                        as the test set, train on all the others. Same as
                        StarDist run_study(cv=False, test_terrace=7).
  --cv on            -> leave-one-terrace-out cross-validation: each terrace is
                        the test fold once, NSD pooled over all folds. Honest
                        but trains K models per config. Same as StarDist cv=True.
Both drive the datamodule's per-terrace split (GardenEllipseDataset
split_mode=2), a terrace-level (spatial) holdout rather than its default
per-date split -- every terrace is fully in either train or test, never both.

Run it with the ellipse-rcnn virtualenv (NOT as `python -m jc...`, which would
trigger the heavy jc package __init__ that this venv can't import). Paths are
resolved relative to the repo, so any working directory is fine:

    .venv-ellipse-rcnn/bin/python lib/jc/optimize_ellipse_rcnn.py check
    .venv-ellipse-rcnn/bin/python lib/jc/optimize_ellipse_rcnn.py sweep --tau 20
    .venv-ellipse-rcnn/bin/python lib/jc/optimize_ellipse_rcnn.py sweep --cv

Why tau is fixed, not maximized: tau is the boundary tolerance (px). A larger
tau inflates every model's NSD equally and makes the metric non-discriminative,
so it's held at the calibrated ~20 px band where configs actually separate.
"""

import argparse
import importlib.util
import os
import sys
import warnings
from pathlib import Path

# Curb CUDA fragmentation across the many fits a sweep runs (multi-scale configs
# each train 7 fold-models in one process). Must be set before torch initialises
# CUDA, hence at import time.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# --- repo-relative paths (this file lives at <repo>/lib/jc/) -----------------
REPO = Path(__file__).resolve().parents[2]
ANNOTATIONS = REPO / "annotations"
DATA_IMAGES = REPO / "data" / "images"
CRATER_WEIGHTS = REPO / "ellipse-rcnn" / "crater-rcnn" / "model.safetensors"
DEFAULT_CKPT_DIR = REPO / "ellipse-rcnn" / "checkpoints" / "opt_sweep"
TERRACES = (1, 2, 3, 4, 5, 6, 7)  # ST-6 included: it has full pot + plant annotations

# --- load surface_metrics standalone (numpy+scipy only), bypassing jc.__init__
_sm_spec = importlib.util.spec_from_file_location(
    "jc_surface_metrics", Path(__file__).with_name("surface_metrics.py")
)
surface_metrics = importlib.util.module_from_spec(_sm_spec)
_sm_spec.loader.exec_module(surface_metrics)
mean_nsd_ellipse = surface_metrics.mean_nsd_ellipse


# ===========================================================================
# check: annotation sanity
# ===========================================================================
# Thresholds are deliberately loose -- they flag *implausible* labels, not just
# eccentric ones. Pots here run to ~0.70 circularity (~1.4 aspect), so 3x is
# well past any real pot.
RADIUS_PCT_MAX = 50.0   # radius > half the image dimension is impossible
ASPECT_MAX = 3.0        # major/minor axis ratio above this = likely corrupt
OOB_MARGIN = 0.05       # ellipse may exceed the frame by at most 5% of a side


def _annotation_files():
    files = []
    for i in TERRACES:
        files += [str(p) for p in sorted((ANNOTATIONS / f"ST-{i}").glob("*"))]
    return files


def check_annotations(max_report: int = 40) -> int:
    """Parse every pot and print the ones that look corrupted. Returns the flag count."""
    from ellipse_rcnn.core.parser import parse

    parser_dict = parse(_annotation_files(), list(TERRACES))
    total, flagged, lines = 0, 0, []
    for terrace, dates in parser_dict.items():
        for date, objects in dates.items():
            for k, p in enumerate(objects["pots"]):
                total += 1
                xr_abs, yr_abs = p.x_radius_abs, p.y_radius_abs
                reasons = []
                if p.x_radius <= 0 or p.y_radius <= 0:
                    reasons.append(f"non-positive radius (x={p.x_radius:.1f}%, y={p.y_radius:.1f}%)")
                if p.x_radius > RADIUS_PCT_MAX or p.y_radius > RADIUS_PCT_MAX:
                    reasons.append(f"radius > half image (x={p.x_radius:.1f}%, y={p.y_radius:.1f}%)")
                lo, hi = min(xr_abs, yr_abs), max(xr_abs, yr_abs)
                if lo > 0 and hi / lo > ASPECT_MAX:
                    reasons.append(f"aspect {hi/lo:.1f}x (a={hi:.0f}px, b={lo:.0f}px)")
                if not (0 <= p.x_center <= 100 and 0 <= p.y_center <= 100):
                    reasons.append(f"center out of frame (x={p.x_center:.1f}%, y={p.y_center:.1f}%)")
                mx, my = OOB_MARGIN * p.original_width, OOB_MARGIN * p.original_height
                if (p.x_center_abs - xr_abs < -mx or p.x_center_abs + xr_abs > p.original_width + mx
                        or p.y_center_abs - yr_abs < -my or p.y_center_abs + yr_abs > p.original_height + my):
                    reasons.append("ellipse exceeds image bounds")
                if reasons:
                    flagged += 1
                    lines.append(f"  [{terrace}/{date} pot#{k}] " + "; ".join(reasons))

    print(f"Checked {total} pots across {len(parser_dict)} terraces.")
    print(f"Flagged {flagged} suspicious pot(s).")
    for ln in lines[:max_report]:
        print(ln)
    if flagged > max_report:
        print(f"  ... and {flagged - max_report} more (raise --max-report to see all).")
    if flagged == 0:
        print("  Nothing looks corrupted by these heuristics.")
    return flagged


# ===========================================================================
# sweep: fine-tune configs and compare NSD
# ===========================================================================
# Edit this list to change what the sweep tries. `els` = ellipse_loss_scale.
# `els` = ellipse_loss_scale. `min_size` (a tuple) turns on multi-scale training,
# the fix for the pot-scale generalization gap on ST-1/ST-5; omit it for the fixed
# 256/512 single scale. Ranges are kept conservative and always include 256 so the
# already-decent terraces aren't disturbed. Eval runs at the largest min_size.
CONFIGS = [
    dict(name="C3_single",       lr=3e-4, wd=1e-4, els=2.0),                                       # control: single-scale 256/512
    dict(name="MS_256_512",      lr=3e-4, wd=1e-4, els=2.0, min_size=(256, 384, 512), max_size=1024),
    dict(name="MS_256_512_els1", lr=3e-4, wd=1e-4, els=1.0, min_size=(256, 384, 512), max_size=1024),
    # milder range / earlier single-scale lr sweep -- uncomment to explore further:
    # dict(name="MS_256_384",  lr=3e-4, wd=1e-4, els=2.0, min_size=(256, 320, 384), max_size=768),
    # dict(name="C4_els2_lr2", lr=2e-4, wd=1e-4, els=2.0),
    # dict(name="C4_els2_lr4", lr=4e-4, wd=1e-4, els=2.0),
    # dict(name="C4_els2_lr5", lr=5e-4, wd=1e-4, els=2.0),
]


# Detection confidence thresholds swept post-hoc against NSD (the model runs at a
# low box_score_thresh, so raising this only re-filters existing predictions -- no
# re-inference). High end is finer because precision is where the pooled CV loss is.
SCORE_THRESH_GRID = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)


def _predict_fold(model, dm, dev):
    """Run `model` over dm's held-out terrace; return (targets, predictions,
    shapes) as the native dicts mean_nsd_ellipse consumes. Predictions keep the
    model's low box_score_thresh so score_thresh can be swept afterwards."""
    import torch

    dm.setup()
    tgt, prd, shp = [], [], []
    with torch.no_grad():
        for images, targets in dm.val_dataloader():
            preds = model([im.to(dev) for im in images])
            for im, t, pr in zip(images, targets, preds):
                shp.append(tuple(im.shape[-2:]))
                tgt.append({"ellipse_params": t["ellipse_params"]})
                prd.append({"ellipse_params": pr["ellipse_params"].cpu(),
                            "scores": pr["scores"].cpu()})
    return tgt, prd, shp


def _prf(r):
    """Detection precision / recall / F1 from an NSDResult's tp/fp/fn."""
    p = r.tp / (r.tp + r.fp) if (r.tp + r.fp) else float("nan")
    rec = r.tp / (r.tp + r.fn) if (r.tp + r.fn) else float("nan")
    f1 = 2 * p * rec / (p + rec) if (p + rec) else float("nan")
    return p, rec, f1


def _summarize(cfg_name, val_loss, fold_data, tau):
    """
    Print a post-hoc score_thresh sweep (pooled over folds) and, when there is
    more than one fold, a per-terrace breakdown at the best threshold -- so you
    can see whether the loss is a confidence-threshold artifact and/or one bad
    terrace. `fold_data` maps terrace label -> (targets, predictions, shapes).
    Reports the full report-ready set: nsd, penalized nsd, ASSD (px), detection
    P/R/F1, and raw tp/fp/fn.
    Returns (best_score_thresh, NSDResult at that threshold on the pooled preds).
    """
    P_t = [x for lbl in fold_data for x in fold_data[lbl][0]]
    P_p = [x for lbl in fold_data for x in fold_data[lbl][1]]
    P_s = [x for lbl in fold_data for x in fold_data[lbl][2]]

    vl = "" if val_loss is None or val_loss != val_loss else f" val_loss={val_loss:.4f}"
    print(f"\n--- {cfg_name}{vl} | tau={tau:g} ---")
    print(f"  score_thresh sweep (pooled over {len(fold_data)} fold(s)):")
    print(f"    {'thr':>5}{'nsd':>8}{'nsd_sd':>8}{'pen':>8}{'pen_sd':>8}{'assd':>8}{'tp/fp/fn':>16}")
    best = None
    for thr in SCORE_THRESH_GRID:
        r = mean_nsd_ellipse(P_t, P_p, P_s, tau=tau, score_thresh=thr)
        if best is None or r.mean_nsd_penalized > best[1].mean_nsd_penalized:
            best = (thr, r)
        print(f"    {thr:>5.2f}{r.mean_nsd:>8.3f}{r.nsd_std:>8.3f}{r.mean_nsd_penalized:>8.3f}"
              f"{r.nsd_penalized_std:>8.3f}{r.mean_assd:>8.2f}{f'{r.tp}/{r.fp}/{r.fn}':>16}")
    best_thr, best_r = best
    p, rec, f1 = _prf(best_r)
    print(f"    -> best pen @ thr={best_thr:.2f}: nsd={best_r.mean_nsd:.3f}±{best_r.nsd_std:.3f} "
          f"pen={best_r.mean_nsd_penalized:.3f}±{best_r.nsd_penalized_std:.3f} "
          f"assd={best_r.mean_assd:.2f}±{best_r.assd_std:.2f} "
          f"P={p:.3f} R={rec:.3f} F1={f1:.3f} tp/fp/fn={best_r.tp}/{best_r.fp}/{best_r.fn} "
          f"n_images={best_r.n_images}")

    if len(fold_data) > 1:
        print(f"  per-terrace (at thr={best_thr:.2f}):")
        print(f"    {'terrace':>9}{'nsd':>8}{'nsd_sd':>8}{'pen':>8}{'pen_sd':>8}{'assd':>8}"
              f"{'P':>7}{'R':>7}{'F1':>7}{'tp/fp/fn':>16}")
        for lbl in sorted(fold_data):
            t, pr, s = fold_data[lbl]
            r = mean_nsd_ellipse(t, pr, s, tau=tau, score_thresh=best_thr)
            p, rec, f1 = _prf(r)
            print(f"    {lbl:>9}{r.mean_nsd:>8.3f}{r.nsd_std:>8.3f}{r.mean_nsd_penalized:>8.3f}"
                  f"{r.nsd_penalized_std:>8.3f}{r.mean_assd:>8.2f}"
                  f"{p:>7.3f}{rec:>7.3f}{f1:>7.3f}{f'{r.tp}/{r.fp}/{r.fn}':>16}")
    return best_thr, best_r


def _train_and_eval(cfg, held_terraces, tau, batch_size, max_epochs, ckpt_dir):
    """Fine-tune `cfg` once per held-out terrace -- using the datamodule's
    per-terrace split (GardenDataModule split_mode=2) -- collect per-fold
    predictions, then report a score_thresh sweep + per-terrace breakdown."""
    import gc
    import statistics

    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
    from safetensors.torch import load_file
    from ellipse_rcnn.pl import EllipseRCNNModule
    from ellipse_rcnn.data.garden import GardenDataModule

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pretrained = load_file(str(CRATER_WEIGHTS))
    fold_data, val_losses = {}, []

    for held in held_terraces:
        pl.seed_everything(0, workers=True)  # same init/order for every config
        # Multi-scale (min_size given as a tuple) feeds larger images -> more VRAM,
        # so drop to batch 2 on the 4 GB GPU when it's on.
        bs = min(batch_size, 2) if cfg.get("min_size") else batch_size
        dm = GardenDataModule(annotations_dir=str(ANNOTATIONS) + "/", data_dir=str(DATA_IMAGES),
                              batch_size=bs, num_workers=2,
                              split_mode=2, val_terrace_idx=held, terraces_idx=list(TERRACES))
        model_kwargs = dict(num_classes=2, ellipse_loss_scale=cfg["els"])
        if cfg.get("min_size"):
            # EllipseRCNNTransform.torch_choice()s a min_size per training iteration
            # (multi-scale) and rescales the ellipse targets to match (resize_ellipses),
            # so this is scale augmentation with no target-poisoning risk.
            model_kwargs["min_size"] = tuple(cfg["min_size"])
            model_kwargs["max_size"] = cfg.get("max_size", 1024)
        m = EllipseRCNNModule(lr=cfg["lr"], weight_decay=cfg["wd"], **model_kwargs)
        m.load_state_dict(pretrained, strict=False)
        ckpt = ModelCheckpoint(monitor="val/loss_total", mode="min", save_top_k=1,
                               dirpath=str(Path(ckpt_dir) / cfg["name"] / f"ST-{held}"),
                               filename="best", auto_insert_metric_name=False)
        es = EarlyStopping(monitor="val/loss_total", patience=6, mode="min")
        trainer = pl.Trainer(accelerator="auto", precision="bf16-mixed",
                             max_epochs=max_epochs, callbacks=[ckpt, es],
                             enable_progress_bar=False, logger=False,
                             enable_model_summary=False)
        trainer.fit(m, datamodule=dm)
        val_losses.append(float(ckpt.best_model_score))

        state = torch.load(ckpt.best_model_path, map_location="cpu",
                           weights_only=False)["state_dict"]
        m.load_state_dict(state)
        m = m.eval().to(dev)
        fold_data[f"ST-{held}"] = _predict_fold(m, dm, dev)
        del m, trainer
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()

    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    best_thr, best_r = _summarize(cfg["name"], statistics.mean(val_losses), fold_data, tau)
    return dict(val_loss=statistics.mean(val_losses), thr=best_thr, nsd=best_r.mean_nsd,
                pen=best_r.mean_nsd_penalized, tp=best_r.tp, fp=best_r.fp, fn=best_r.fn,
                n_folds=len(held_terraces))


def sweep(cv=False, test_terrace=7, tau=20.0, batch_size=4,
          max_epochs=40, ckpt_dir=DEFAULT_CKPT_DIR):
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    held_terraces = list(TERRACES) if cv else [test_terrace]
    print(f"Terraces: {TERRACES}")
    kind = "Leave-one-terrace-out CV" if cv else f"Single holdout (test=ST-{test_terrace})"
    print(f"{kind}: holding out {['ST-%d' % t for t in held_terraces]} "
          f"| each config trains {len(held_terraces)} model(s)\n", flush=True)

    results = []
    for cfg in CONFIGS:
        ms = cfg.get("min_size")
        print(f">>> {cfg['name']}  (els={cfg['els']}, lr={cfg['lr']:.0e}"
              f"{', min_size=' + str(tuple(ms)) if ms else ''}) ...", flush=True)
        try:
            r = _train_and_eval(cfg, held_terraces, tau, batch_size, max_epochs, ckpt_dir)
            results.append((cfg, r))
        except Exception as e:
            print(f"    {cfg['name']} FAILED: {type(e).__name__}: {e}", flush=True)

    if not results:
        print("No config completed.")
        return
    # Every row is reported at its own best score_thresh (`thr`).
    print(f"\n=== SWEEP SUMMARY (tau={tau:g}, best score_thresh per config, higher nsd = better) ===")
    print(f"{'config':<14}{'els':>5}{'lr':>8}{'val_loss':>10}{'thr':>6}{'nsd':>8}{'pen':>8}{'tp/fp/fn':>14}")
    for cfg, r in sorted(results, key=lambda x: -x[1]["pen"]):
        tag = f"{r['tp']}/{r['fp']}/{r['fn']}"
        print(f"{cfg['name']:<14}{cfg['els']:>5}{cfg['lr']:>8.0e}{r['val_loss']:>10.4f}"
              f"{r['thr']:>6.2f}{r['nsd']:>8.3f}{r['pen']:>8.3f}{tag:>14}")
    best = max(results, key=lambda x: x[1]["pen"])
    print(f"\nbest by penalized NSD: {best[0]['name']} "
          f"(pen={best[1]['pen']:.3f} @ thr={best[1]['thr']:.2f})")


def rescore(config_names=None, cv=True, test_terrace=7, tau=20.0, ckpt_dir=DEFAULT_CKPT_DIR):
    """
    Re-score already-trained fold checkpoints (NO training): per-terrace
    breakdown + post-hoc score_thresh sweep. For each config it loads the newest
    *.ckpt in each <ckpt_dir>/<config>/ST-<t>/ directory and runs inference.
    """
    import torch
    from ellipse_rcnn.pl import EllipseRCNNModule
    from ellipse_rcnn.data.garden import GardenDataModule

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    held_terraces = list(TERRACES) if cv else [test_terrace]
    names = config_names or [c["name"] for c in CONFIGS]
    kind = "CV (all terraces)" if cv else f"single holdout ST-{test_terrace}"
    print(f"Re-scoring {names} | {kind} | tau={tau:g}", flush=True)

    for name in names:
        # The input-resize transform (min_size/max_size) is NOT stored in the
        # checkpoint -- it's built from the constructor args. A multi-scale config
        # trains/evaluates at min_size[-1] (e.g. 512); rebuilding with the default
        # 256 would score the same weights at the wrong resolution. So recover the
        # config's transform from CONFIGS by name (best-effort; warn if unknown).
        cfg = next((c for c in CONFIGS if c["name"] == name), None)
        infer_kwargs = dict(num_classes=2)  # els is a loss weight -> irrelevant at inference
        if cfg is None:
            print(f"  [warn {name}: not in CONFIGS -> using DEFAULT min_size/max_size; "
                  f"if it was multi-scale these numbers will be wrong]", flush=True)
        elif cfg.get("min_size"):
            infer_kwargs["min_size"] = tuple(cfg["min_size"])
            infer_kwargs["max_size"] = cfg.get("max_size", 1024)
        fold_data = {}
        for held in held_terraces:
            fold_dir = Path(ckpt_dir) / name / f"ST-{held}"
            ckpts = sorted(fold_dir.glob("*.ckpt"), key=lambda p: p.stat().st_mtime)
            if not ckpts:
                print(f"  [skip {name}/ST-{held}: no checkpoint in {fold_dir}]", flush=True)
                continue
            m = EllipseRCNNModule(lr=1e-4, weight_decay=1e-4, **infer_kwargs)
            state = torch.load(str(ckpts[-1]), map_location="cpu", weights_only=False)["state_dict"]
            m.load_state_dict(state)
            m = m.eval().to(dev)
            dm = GardenDataModule(annotations_dir=str(ANNOTATIONS) + "/", data_dir=str(DATA_IMAGES),
                                  batch_size=4, num_workers=2,
                                  split_mode=2, val_terrace_idx=held, terraces_idx=list(TERRACES))
            fold_data[f"ST-{held}"] = _predict_fold(m, dm, dev)
            del m
            if dev == "cuda":
                torch.cuda.empty_cache()
        if fold_data:
            _summarize(name, None, fold_data, tau)
        else:
            print(f"  {name}: no checkpoints found under {ckpt_dir}", flush=True)


def final(config_name="MS_256_512", tau=20.0, batch_size=4, epochs=25,
          score_thresh=0.7, ckpt_dir=DEFAULT_CKPT_DIR):
    """
    Train ONE config (chosen by name from CONFIGS) on ALL terraces -- no held-out
    fold -- and save a single deliverable checkpoint plus a JSON recording the
    winning recipe. This is the last step after CV has picked a config.

    There is no validation set here (all data is training data), so validation is
    disabled and there is no early stopping: the run trains a FIXED `epochs`. Pick
    `epochs` from where the CV folds' val loss plateaued -- too many will overfit,
    too few will underfit, and nothing here will warn you either way.
    """
    import gc
    import json

    import torch
    import pytorch_lightning as pl
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader
    from ellipse_rcnn.pl import EllipseRCNNModule
    from ellipse_rcnn.data.garden import GardenEllipseDataset
    from ellipse_rcnn.data.utils import collate_fn

    cfg = next((c for c in CONFIGS if c["name"] == config_name), None)
    if cfg is None:
        raise SystemExit(f"config {config_name!r} not in CONFIGS: "
                         f"{[c['name'] for c in CONFIGS]}")

    out_dir = Path(ckpt_dir) / "final" / config_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(0, workers=True)
    bs = min(batch_size, 2) if cfg.get("min_size") else batch_size
    train_ds = GardenEllipseDataset(annotations_dir=str(ANNOTATIONS) + "/", data_dir=str(DATA_IMAGES),
                                    train=True, split_mode=3, terraces_idx=list(TERRACES))
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True,
                          collate_fn=collate_fn, num_workers=2)
    ms = cfg.get("min_size")
    print(f"Training {config_name} (els={cfg['els']}, lr={cfg['lr']:.0e}"
          f"{', min_size=' + str(tuple(ms)) if ms else ''}) on ALL {len(train_ds)} images "
          f"({len(TERRACES)} terraces) for {epochs} epochs, bs={bs}\n", flush=True)

    model_kwargs = dict(num_classes=2, ellipse_loss_scale=cfg["els"])
    if ms:
        model_kwargs["min_size"] = tuple(ms)
        model_kwargs["max_size"] = cfg.get("max_size", 1024)
    m = EllipseRCNNModule(lr=cfg["lr"], weight_decay=cfg["wd"], **model_kwargs)
    m.load_state_dict(load_file(str(CRATER_WEIGHTS)), strict=False)

    # No val set -> disable validation entirely (no monitor, no early stop, no
    # sanity check); train the fixed budget and save the final weights.
    trainer = pl.Trainer(accelerator="auto", precision="bf16-mixed", max_epochs=epochs,
                         limit_val_batches=0, num_sanity_val_steps=0,
                         enable_progress_bar=False, logger=False, enable_model_summary=False)
    trainer.fit(m, train_dataloaders=train_dl)

    final_path = out_dir / "final.ckpt"
    trainer.save_checkpoint(str(final_path))
    meta = dict(config=cfg, tau=tau, score_thresh=score_thresh, epochs=epochs,
                batch_size=bs, terraces=list(TERRACES), n_images=len(train_ds),
                weights=str(final_path))
    (out_dir / "final_config.json").write_text(json.dumps(meta, indent=2))
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"\nSaved deliverable checkpoint -> {final_path}")
    print(f"Recorded recipe              -> {out_dir / 'final_config.json'}")
    print(f"At inference, filter predictions with score_thresh={score_thresh} "
          f"(the CV-chosen value); tau={tau:g} is only for scoring.")


# ===========================================================================
def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    pc = sub.add_parser("check", help="annotation sanity check")
    pc.add_argument("--max-report", type=int, default=40)

    ps = sub.add_parser("sweep", help="fine-tune configs and compare NSD")
    ps.add_argument("--cv", action="store_true",
                    help="leave-one-terrace-out CV (default: single ST-7 holdout)")
    ps.add_argument("--test-terrace", type=int, default=7,
                    help="terrace held out as test when --cv is off (default 7)")
    ps.add_argument("--tau", type=float, default=20.0, help="NSD tolerance px (default 20)")
    ps.add_argument("--batch-size", type=int, default=4)
    ps.add_argument("--max-epochs", type=int, default=40)
    ps.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))

    pr = sub.add_parser("rescore",
                        help="re-score saved fold checkpoints (no training): per-terrace + score_thresh sweep")
    pr.add_argument("--config", action="append", dest="configs",
                    help="config name(s) to rescore (repeatable); default all in CONFIGS")
    pr.add_argument("--cv", action="store_true",
                    help="rescore all terrace folds (default: single --test-terrace)")
    pr.add_argument("--test-terrace", type=int, default=7)
    pr.add_argument("--tau", type=float, default=20.0, help="NSD tolerance px (default 20)")
    pr.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))

    pf = sub.add_parser("final",
                        help="train ONE config on ALL terraces (no held-out fold) and save the deliverable")
    pf.add_argument("--config", default="MS_256_512",
                    help="config name from CONFIGS to train (default MS_256_512)")
    pf.add_argument("--epochs", type=int, default=25,
                    help="fixed epoch budget -- no val/early-stop here (default 25)")
    pf.add_argument("--batch-size", type=int, default=4)
    pf.add_argument("--score-thresh", type=float, default=0.7,
                    help="inference confidence threshold to record (CV-chosen; default 0.7)")
    pf.add_argument("--tau", type=float, default=20.0, help="NSD tolerance px to record (default 20)")
    pf.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR))

    args = ap.parse_args()
    if args.mode == "check":
        n = check_annotations(max_report=args.max_report)
        sys.exit(1 if n else 0)  # non-zero exit if anything was flagged
    elif args.mode == "sweep":
        sweep(cv=args.cv, test_terrace=args.test_terrace, tau=args.tau,
              batch_size=args.batch_size, max_epochs=args.max_epochs,
              ckpt_dir=args.ckpt_dir)
    elif args.mode == "rescore":
        rescore(config_names=args.configs, cv=args.cv, test_terrace=args.test_terrace,
                tau=args.tau, ckpt_dir=args.ckpt_dir)
    else:  # final
        final(config_name=args.config, tau=args.tau, batch_size=args.batch_size,
              epochs=args.epochs, score_thresh=args.score_thresh, ckpt_dir=args.ckpt_dir)


if __name__ == "__main__":
    main()

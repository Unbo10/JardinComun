"""
hpo_stardist.py

Optuna hyperparameter search for the fine-tuned StarDist seedling model,
optimizing instance-level Normalized Surface Dice (NSD).

The objective returned to Optuna is `mean_nsd_penalized` (matched-pair NSD with
every false positive / false negative counted as 0), so both boundary quality
and detection completeness are rewarded. Each trial also records `mean_nsd`,
tp/fp/fn and `mean_assd` as user attributes for later inspection.

Workflow
--------
Three stages, deliberately separate, because each answers a different question
and only the first is cheap:

    1. run_study(n_trials=30, epochs=12)     # search, single split, ~4 h
    2. confirm_top_k(study, k=3)             # confirm finalists under CV, ~3 h
    3. train_final(params, prob_thresh=...)  # train the deliverable

Nothing chains automatically. Stage 2 does not train a deployable model (its
fold-models are throwaway), and stage 3 is a decision you make after reading
stage 2's table -- `confirm_top_k(..., train_best=True)` will chain into it if
you want, but that is opt-in.

Validation strategy
-------------------
**Leave-one-terrace-out cross-validation** (`cv=True`) holds each terrace out as
the validation fold exactly once while training on the union of the others, so
every image is scored by a model that never saw its terrace, and the objective is
one NSD pooled over all folds. That is the honest measurement -- but it trains K
models per trial, so it is affordable for confirming a handful of finalists and
not for a 30-trial search. Hence `cv=False` (single held-out terrace) is the
default for `run_study`, and CV is applied in stage 2 via `confirm_top_k`.

Note on what may be reported: under `cv=False` the held-out terrace (default
ST-7) selects both the hyperparameters and `prob_thresh`, so its score is
optimistic; and `train_final` then trains on every terrace including that one.
Report the stage-2 CV numbers, or a terrace excluded from `terraces_idx`
throughout -- not the search score.

Detection threshold
-------------------
`prob_thresh` is calibrated per trial against NSD itself: every value in
`PROB_THRESH_GRID` is scored from a single forward pass (`_predict_multi_threshold`)
and the trial reports its best. It is neither frozen nor searched by Optuna.

This replaces StarDist's `optimize_thresholds`, which optimises its own detection
criterion rather than the objective. That mismatch mattered: on a fixed model it
alone swung `mean_nsd_penalized` from 0.104 to 0.151 -- comparable to the spread
across entire hyperparameter configurations -- so trials were partly ranked by
their calibration instead of their hyperparameters.

The usual caveat still applies: the threshold is picked on held-out data, so it
carries mild optimism (one scalar over the pooled folds). Report the final model
on data untouched by the search if you need a clean number.

Design notes
------------
* Images are read/normalized ONCE (in `run_study`); only the model is rebuilt
  per fold/trial.
* Every fit gets a FRESH copy of the pretrained weights in a throwaway model dir
  (`models/hpo/<name>`, cleared each fit), so the good existing model in
  `models/plantas_finetune_he` is never touched.
* No mid-training pruning: `StarDist2D.train()` exposes no callback hook, so a
  trial can't report intermediate values. We keep trials short and rely on the
  TPE sampler instead. `tf.keras.backend.clear_session()` runs before every fit
  so VRAM doesn't accumulate across folds/trials on a small (4 GB) GPU.
* The study uses SQLite storage with `load_if_exists=True`, so an interrupted
  run resumes where it left off.

Architecture fields (`n_rays`, `grid`, backbone depth) are fixed by the
pretrained weights and are NOT part of the search space; only training-time
hyperparameters are tuned.

GPU note: `.venv-stardist` ships `tensorflow[and-cuda]`, but TF only finds the
bundled CUDA libs via a startup hook installed by `lib/install_cuda_gpu_fix.py`
(already applied to this venv). If a fresh venv reports no GPU, re-run that
installer once; otherwise no LD_LIBRARY_PATH export is needed.
"""

import contextlib
import io
import os
from functools import partial
from pathlib import Path

import numpy as np
import optuna

try:
    from .train_stardist import (
        augmenter,
        load_pretrained_as_local_copy,
        _load_image_mask,
    )
    from .eval_stardist_model import _auto_n_tiles
    from .surface_metrics import NSDAccumulator, labels_to_masks
except ImportError:
    from jc.train_stardist import (
        augmenter,
        load_pretrained_as_local_copy,
        _load_image_mask,
    )
    from jc.eval_stardist_model import _auto_n_tiles
    from jc.surface_metrics import NSDAccumulator, labels_to_masks

#*Candidate detection thresholds swept per trial (see `_predict_multi_threshold`).
#*Range brackets the two operating points StarDist's own optimize_thresholds picked
#*in practice (0.297 and 0.576); on a FIXED model, mean_nsd_penalized varied
#*0.104 -> 0.151 across it, i.e. as much as the hyperparameters themselves -- which
#*is why it has to be controlled rather than left to a different criterion.
#*Deliberately coarse: the NSD-vs-threshold curve is flat near its peak, and each
#*extra grid point costs a full NMS + polygon rasterization (~1.7s/image), so a
#*finer grid buys ranking accuracy that rounds away. Refine on the final model.
PROB_THRESH_GRID = (0.15, 0.25, 0.35, 0.45, 0.55)
NMS_THRESH = 0.3


def quiet_logs(cpp_level: str = "2", python_level: str = "ERROR") -> None:
    """
    Silence TensorFlow's device/allocator chatter so a study's output is just the
    per-trial progress lines.

    Covers the three separate sources that each ignore the others' settings:
      * TF's C++ layer (`TF_CPP_MIN_LOG_LEVEL`) -- "Created device ... with 2151
        MB memory", "Garbage collection: deallocate free memory regions", the
        BFC allocator dumps. `jc/__init__.py` already sets this at import time,
        which is the only moment it takes effect; calling it here again is a
        no-op unless TF has not been imported yet.
      * TF's Python logger.
      * absl, which TF routes some warnings through.

    `cpp_level`: "0" all, "1" no INFO, "2" no INFO/WARNING (default), "3" also
    no ERROR. 2 is deliberate -- at 3 a genuine failure goes silent, and OOM
    warnings during a search are worth seeing even when the trial recovers.
    """
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = cpp_level
    try:
        import tensorflow as tf

        tf.get_logger().setLevel(python_level)
        tf.autograph.set_verbosity(0)
    except Exception:
        pass
    try:
        import absl.logging

        absl.logging.set_verbosity(getattr(absl.logging, python_level.lower(), absl.logging.ERROR))
    except Exception:
        pass


@contextlib.contextmanager
def _muted_stdout(enabled: bool = True):
    """
    Swallow stdout from a block.

    StarDist/csbdeep announce "Loading network weights from 'weights_best.h5'."
    and friends with bare `print`, so no logging level touches them. That is one
    line per fit, i.e. 210 lines for a 30-trial CV run. Kept deliberately narrow
    -- wrapping only model construction, never training or scoring -- so a real
    error is never hidden. Exceptions propagate untouched.
    """
    if not enabled:
        yield
        return
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


def _enable_gpu_memory_growth():
    """Same memory-growth setup as train_stardist.finetune; harmless if no GPU."""
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            #*Already initialized, but growth can only be set before init.
            pass


# --------------------------------------------------------------------------- #
# Data loading / fold construction
# --------------------------------------------------------------------------- #
def load_terraces_grouped(images_dir, masks_dir, terraces_idx):
    """
    Load every terrace separately -> {terrace_idx: (X, Y)}, with images
    percentile-normalized exactly as training/eval do (`_load_image_mask`).
    Used to build leave-one-terrace-out CV folds.
    """
    grouped = {}
    for idx in terraces_idx:
        img_folder = Path(images_dir) / f"ST-{idx}"
        mask_folder = Path(masks_dir) / f"ST-{idx}"
        X, Y = [], []
        for img_path in sorted(img_folder.glob("*.tif")):
            mask_path = mask_folder / img_path.name
            if not mask_path.exists():
                print(f"WARNING: no mask for {img_path}, skipping")
                continue
            x, y = _load_image_mask(img_path, mask_path)
            X.append(x)
            Y.append(y)
        if X:
            grouped[idx] = (X, Y)
        else:
            print(f"WARNING: terrace ST-{idx} has no image/mask pairs, skipping")
    return grouped


def leave_one_terrace_out_folds(grouped):
    """
    Build leave-one-terrace-out CV folds from a grouped dict.

    Returns a list of (held_out_idx, X_trn, Y_trn, X_val, Y_val): each terrace is
    the validation fold once, trained on the union of all the others. Every image
    is validated exactly once, by a model that never saw its terrace.
    """
    idxs = sorted(grouped)
    folds = []
    for held in idxs:
        X_trn, Y_trn = [], []
        for idx in idxs:
            if idx == held:
                continue
            X_trn += grouped[idx][0]
            Y_trn += grouped[idx][1]
        X_val, Y_val = grouped[held]
        folds.append((f"ST-{held}", X_trn, Y_trn, X_val, Y_val))
    return folds


def holdout_terrace_split(grouped, test_terrace):
    """
    Single train/test split: every terrace trains except `test_terrace`, which
    is held out whole as the test set. Returns one fold tuple
    (label, X_trn, Y_trn, X_val, Y_val), shaped like a CV fold so the objective
    consumes it unchanged.
    """
    if test_terrace not in grouped:
        raise ValueError(
            f"test terrace ST-{test_terrace} not among loaded terraces "
            f"{sorted(grouped)}"
        )
    X_trn, Y_trn = [], []
    for idx, (X, Y) in grouped.items():
        if idx == test_terrace:
            continue
        X_trn += X
        Y_trn += Y
    X_val, Y_val = grouped[test_terrace]
    return (f"ST-{test_terrace}", X_trn, Y_trn, X_val, Y_val)


def _fit(params, X_trn, Y_trn, X_val, Y_val, epochs, pretrained_name, basedir, name,
         verbose: bool = False):
    """
    Fresh pretrained model -> set sampled config -> train. Returns the model.
    Raises on failure so the caller can score the whole trial 0.0.

    Deliberately does NOT call `model.optimize_thresholds`. That routine picks
    prob/nms by StarDist's own detection criterion, which is not the objective
    being optimized here, and it re-picks per fit -- so trials ended up ranked
    partly by their threshold calibration rather than by their hyperparameters.
    The threshold is instead swept against NSD itself in `objective`, which is
    both consistent with the reported metric and considerably cheaper (one
    forward pass covers the whole grid).
    """
    import tensorflow as tf

    tf.keras.backend.clear_session()  #*release VRAM held by the previous fit

    #*Only the weight-loading banner is muted; training and scoring stay visible.
    #*on_existing="overwrite": this directory is scratch, rewritten once per fit
    #*(7 fits x 30 trials), so backing it up would leave hundreds of dead copies.
    #*Nothing of value lives here -- the deliverable is trained by train_final.
    with _muted_stdout(not verbose):
        model = load_pretrained_as_local_copy(
            pretrained_name, name, basedir, on_existing="overwrite"
        )
    model.config.train_learning_rate = params["train_learning_rate"]
    model.config.train_epochs = epochs
    model.config.train_steps_per_epoch = params["steps_per_epoch"]
    model.config.train_patch_size = [params["patch_size"], params["patch_size"]]
    model.config.train_batch_size = params["train_batch_size"]

    model.train(
        X_trn,
        Y_trn,
        validation_data=(X_val, Y_val),
        augmenter=augmenter if params["augmentate_data"] else None,
    )
    return model


def _predict_multi_threshold(model, x, prob_threshs, nms_thresh=NMS_THRESH, n_tiles=None):
    """
    One forward pass -> instance labels at EVERY candidate `prob_thresh`.

    Uses StarDist's *sparse* path: `predict_sparse` runs the network once at the
    lowest candidate threshold and returns only the surviving candidates as flat
    (prob, dist, points) arrays. Every higher threshold is then a boolean mask
    over those few hundred candidates followed by NMS -- so the CNN, which
    dominates the cost, runs once instead of once per candidate.

    The sparse route matters for more than speed: `predict_instances` defaults to
    sparse=True, and the dense route disagrees with it slightly at low thresholds
    (it recovers marginally different candidates). Staying sparse keeps these
    labels bit-identical to a plain `predict_instances(x, prob_thresh=t)`.

    Returns {prob_thresh: label_image}.
    """
    if n_tiles is None:
        n_tiles = _auto_n_tiles(x.shape)

    prob_threshs = tuple(sorted(prob_threshs))
    prob, dist, points = model.predict_sparse(
        x, prob_thresh=prob_threshs[0], n_tiles=n_tiles, show_tile_progress=False
    )

    shape_inst = x.shape[:2]
    out = {}
    for t in prob_threshs:
        keep = prob >= t
        lab, _ = model._instances_from_prediction(
            shape_inst,
            prob[keep],
            dist[keep],
            points=points[keep],
            prob_thresh=t,
            nms_thresh=nms_thresh,
        )
        out[t] = lab
    return out


# --------------------------------------------------------------------------- #
# Optuna objective + study runner
# --------------------------------------------------------------------------- #
def _make_progress_callback(n_trials):
    """
    Build an Optuna callback that prints one line per finished trial: its NSD,
    how long it took (Optuna already timestamps start/complete), and the running
    best -- a live progress readout so you can gauge how long the study will run.
    """
    def _cb(study, trial):
        dur = ""
        if trial.datetime_start and trial.datetime_complete:
            dur = f" {(trial.datetime_complete - trial.datetime_start).total_seconds():.0f}s"
        val = "nan" if trial.value is None else f"{trial.value:.4f}"
        try:
            best = f"{study.best_value:.4f}"
        except ValueError:  # no completed trial yet
            best = "n/a"
        # trial.number is 0-based; +1 for a human "k of N".
        pt = trial.user_attrs.get("prob_thresh")
        pt_s = f" | prob_thresh={pt:.2f}" if isinstance(pt, float) else ""
        print(
            f"[trial {trial.number + 1}/{n_trials}] nsd_penalized={val}{dur} "
            f"| tp/fp/fn={trial.user_attrs.get('tp')}/"
            f"{trial.user_attrs.get('fp')}/{trial.user_attrs.get('fn')}"
            f"{pt_s} | best={best}",
            flush=True,
        )

    return _cb


def objective(
    trial: optuna.Trial,
    folds,
    tau: float,
    epochs: int = 15,
    iou_thresh: float = 0.5,
    prob_threshs=PROB_THRESH_GRID,
    nms_thresh: float = NMS_THRESH,
    pretrained_name: str = "2D_versatile_he",
    basedir: str = "models/hpo",
    name: str = "plantas_hpo",
) -> float:
    """
    One Optuna trial: sample hyperparameters, then for every fold fine-tune a
    fresh StarDist model and predict its held-out images with those SAME
    hyperparameters. NSD is pooled over all folds (each image scored exactly
    once) and `mean_nsd_penalized` is returned, to be maximized.

    Detection threshold
    -------------------
    `prob_thresh` is NOT a searched hyperparameter and is NOT frozen. Every
    candidate in `prob_threshs` is scored from the same forward pass, and the
    trial reports its BEST value -- i.e. "how good is this configuration once
    its detector is calibrated", which is what you would actually deploy.

    Freezing it would have penalised configurations whose natural operating
    point sits elsewhere; searching it would have burned a full training run per
    threshold value, when re-thresholding an existing prediction is nearly free.
    Letting StarDist's `optimize_thresholds` pick it (the previous behaviour) was
    worse still: it optimises a different criterion than the objective, so trials
    were ranked partly by their calibration rather than their hyperparameters.

    The winning threshold is stored as the `prob_thresh` user attribute, and the
    whole curve as `nsd_by_prob_thresh` -- pass the former to `train_final`.

    `folds` is a list of (label, X_trn, Y_trn, X_val, Y_val). A single-split
    study passes a 1-element list; leave-one-terrace-out CV passes K folds.

    Failures (e.g. GPU OOM for an over-large batch/patch combo) are caught and
    scored 0.0 so a single bad trial doesn't abort the whole study.
    """
    params = {
        #*Lower bound raised from 1e-6: every trial sampled below ~5e-6 collapsed
        #*to a single detected instance, burning a full fit to score ~0.
        "train_learning_rate": trial.suggest_float(
            "train_learning_rate", 1e-5, 3e-4, log=True
        ),
        "train_batch_size": trial.suggest_categorical("train_batch_size", [1, 2]),
        "steps_per_epoch": trial.suggest_int("steps_per_epoch", 50, 150),
        "augmentate_data": trial.suggest_categorical("augmentate_data", [True, False]),
        "patch_size": trial.suggest_categorical("patch_size", [256, 384]),
    }

    #*One accumulator per candidate threshold. Scoring is streamed image by image
    #*(matching never crosses image boundaries, so this is identical to pooling
    #*masks first) and a fold's predictions are freed before the next fold trains.
    prob_threshs = tuple(prob_threshs)
    accs = {t: NSDAccumulator(tau, iou_thresh=iou_thresh) for t in prob_threshs}
    #*Per-fold copies as well as the pooled ones. A pooled CV score cannot tell
    #*you whether the model is mediocre everywhere or good on six terraces and
    #*catastrophic on the seventh -- and those call for opposite responses.
    #*Costs nothing: these hold per-pair scalars, not masks.
    fold_accs = {
        lbl: {t: NSDAccumulator(tau, iou_thresh=iou_thresh) for t in prob_threshs}
        for lbl, *_ in folds
    }
    n_failed = 0
    try:
        for _label, X_trn, Y_trn, X_val, Y_val in folds:
            model = _fit(
                params, X_trn, Y_trn, X_val, Y_val, epochs,
                pretrained_name, basedir, name,
            )
            for x, y_true in zip(X_val, Y_val):
                try:
                    labels_by_t = _predict_multi_threshold(
                        model, x, prob_threshs, nms_thresh
                    )
                except Exception as e:
                    #*Scored as a total miss (every GT instance an FN), NOT
                    #*skipped. Skipping would let a configuration that OOMs on
                    #*the hardest images be judged only on the easy ones and so
                    #*outrank a config that handled all of them -- an optimizer
                    #*will happily exploit that. A config that cannot predict an
                    #*image cannot be deployed on it either.
                    print(f"WARNING: prediction failed, scored as all-FN: {e}")
                    n_failed += 1
                    gt_masks = labels_to_masks(y_true)
                    for t, a in accs.items():
                        a.add_image(gt_masks, [])
                        fold_accs[_label][t].add_image(gt_masks, [])
                    continue
                for t, lab in labels_by_t.items():
                    accs[t].add_labels(y_true, lab)
                    fold_accs[_label][t].add_labels(y_true, lab)
                del labels_by_t
            del model

        results = {t: a.result() for t, a in accs.items()}
        #*NaN (no matched pairs at all) is the worst possible outcome, not a tie.
        def _score(t):
            v = results[t].mean_nsd_penalized
            return v if v == v else -1.0
        best_t = max(prob_threshs, key=_score)
        res = results[best_t]
    except Exception as e:  # OOM, degenerate config, training crash, ...
        print(f"[trial {trial.number}] failed, scoring 0.0: {type(e).__name__}: {e}")
        trial.set_user_attr("error", f"{type(e).__name__}: {e}")
        #*A GPU OOM leaves the TF session holding fragmented device memory, which
        #*would make every later trial fail too. Drop it before returning so one
        #*bad configuration doesn't poison the rest of the study.
        try:
            import tensorflow as tf

            tf.keras.backend.clear_session()
        except Exception:
            pass
        return 0.0

    trial.set_user_attr("prob_thresh", float(best_t))
    trial.set_user_attr("nms_thresh", float(nms_thresh))
    trial.set_user_attr(
        "nsd_by_prob_thresh",
        {str(t): float(results[t].mean_nsd_penalized) for t in prob_threshs},
    )
    trial.set_user_attr("mean_nsd", res.mean_nsd)
    trial.set_user_attr("mean_nsd_penalized", res.mean_nsd_penalized)
    trial.set_user_attr("mean_assd", res.mean_assd)
    #*Std across test images (not pairs, not terraces) -- see NSDResult docstring.
    trial.set_user_attr("nsd_std", res.nsd_std)
    trial.set_user_attr("nsd_penalized_std", res.nsd_penalized_std)
    trial.set_user_attr("assd_std", res.assd_std)
    trial.set_user_attr("n_images", res.n_images)
    trial.set_user_attr("tp", res.tp)
    trial.set_user_attr("fp", res.fp)
    trial.set_user_attr("fn", res.fn)
    trial.set_user_attr("n_folds", len(folds))
    trial.set_user_attr("n_failed_predictions", n_failed)
    #*Per-terrace breakdown AT THE CHOSEN THRESHOLD -- the diagnostic that says
    #*which terrace is dragging the pooled score down.
    per_fold = {}
    for lbl, by_t in fold_accs.items():
        fr = by_t[best_t].result()
        per_fold[lbl] = {
            "nsd_penalized": fr.mean_nsd_penalized,
            "mean_nsd": fr.mean_nsd,
            "mean_assd": fr.mean_assd,
            "tp": fr.tp, "fp": fr.fp, "fn": fr.fn, "n_gt": fr.n_gt,
            #*Same per-SURVEY std ellipse-rcnn's _summarize reports (std across
            #*this terrace's own images), not the across-TERRACE std in
            #*per_terrace_stats below -- the two are different axes, see there.
            "nsd_std": fr.nsd_std,
            "nsd_penalized_std": fr.nsd_penalized_std,
            "n_images": fr.n_images,
        }
    trial.set_user_attr("per_fold", per_fold)
    if len(folds) > 1:
        worst = min(per_fold, key=lambda k: per_fold[k]["nsd_penalized"])
        best_f = max(per_fold, key=lambda k: per_fold[k]["nsd_penalized"])
        print(
            f"  per-fold nsd_penalized @ prob={best_t}: "
            + ", ".join(f"{k}={v['nsd_penalized']:.3f}" for k, v in sorted(per_fold.items()))
            + f"  (worst {worst}, best {best_f})"
        )

    score = res.mean_nsd_penalized
    #*No matched pairs / no GT -> NaN; treat as the worst possible score.
    return float(score) if score == score else 0.0  # score==score is False for NaN


def run_study(
    images_dir="data/stardist/images",
    masks_dir="data/stardist/masks",
    tau: float = 20.0,  # calibrated on plantas_finetune_he (tau_report): matched-pair
                        # boundary distances p50~19 / p90~54 px on ~124px-radius
                        # instances, so tau~20 puts NSD in its discriminative band.
    n_trials: int = 15,
    epochs: int = 15,
    terraces_idx=(1, 2, 3, 4, 5, 6, 7), #*6 can be included because it has polygon and ellipse masks
    #*Default is the CHEAP single split, because this function is normally used
    #*for the search phase. K-fold CV multiplies every trial by len(terraces_idx)
    #*fits (7x here), which is affordable for confirming a handful of finalists
    #*but not for a 30-trial search -- see the two-phase note in the docstring.
    cv: bool = False,
    test_terrace: int = 7,
    iou_thresh: float = 0.5,
    prob_threshs=PROB_THRESH_GRID,
    nms_thresh: float = NMS_THRESH,
    study_name: str = "stardist_nsd_v2",
    storage: str | None = "sqlite:///models/hpo/stardist_nsd_v2.db",
    basedir: str = "models/hpo",
    name: str = "plantas_hpo",
    seed: int = 0,
) -> optuna.Study:
    """
    Run (or resume) the StarDist NSD hyperparameter search.

    Parameters
    ----------
    images_dir, masks_dir : str
        Matched .tif image/mask tree with ST-<idx> subfolders.
    tau : float
        Boundary tolerance (px) for NSD -- calibrate with
        `surface_metrics.tau_report` before committing to a value.
    n_trials, epochs : int
        Study size and (fixed) epochs per fit.
    terraces_idx : tuple[int]
        Terraces to use. Under CV these are also the leave-one-out folds.
    cv : bool
        False (default) = single split holding out one whole terrace
        (`test_terrace`), one fit per trial. True = leave-one-terrace-out
        cross-validation: each trial trains len(terraces_idx) models and NSD is
        pooled across all held-out terraces -- much more honest, but K times the
        cost per trial.

        Intended two-phase use, because a K-fold *search* is not affordable on a
        4 GB GPU: run the search with cv=False (~10 min/trial, so ~30 trials in
        an evening), then re-run cv=True over just the two or three best configs
        via `enqueue_trial` to get an honest cross-terrace number for the ones
        that matter. A 30-trial CV search would be ~30 h for a result the cheap
        split ranks almost as well.
    test_terrace : int
        Terrace held out as the test set when cv=False (default 7). Ignored under
        CV. (Note: under CV every terrace, including this one, is trained on in
        some fold -- if you want terrace 7 kept as a pristine test set, drop it
        from `terraces_idx` and evaluate it separately.)
    storage : str | None
        Optuna storage URL. Default SQLite file lets the study resume if
        interrupted; pass None for an in-memory (non-resumable) study.

    Returns
    -------
    optuna.Study
        Inspect `study.best_params`, `study.best_value` (best
        mean_nsd_penalized) and `study.best_trial.user_attrs`.
    """
    Path(basedir).mkdir(parents=True, exist_ok=True)
    if storage and storage.startswith("sqlite:///"):
        Path(storage[len("sqlite:///") :]).parent.mkdir(parents=True, exist_ok=True)

    quiet_logs()
    _enable_gpu_memory_growth()

    grouped = load_terraces_grouped(images_dir, masks_dir, list(terraces_idx))
    if not grouped:
        raise ValueError("No terraces with data found -- check the data paths.")

    if cv:
        folds = leave_one_terrace_out_folds(grouped)
        layout = ", ".join(f"{lbl}({len(xv)})" for lbl, _, _, xv, _ in folds)
        n_val = sum(len(xv) for _, _, _, xv, _ in folds)
        print(
            f"Leave-one-terrace-out CV: {len(folds)} folds [{layout}], "
            f"{n_val} val images total. Each trial trains {len(folds)} models."
        )
    else:
        lbl, X_trn, Y_trn, X_val, Y_val = holdout_terrace_split(grouped, test_terrace)
        folds = [(lbl, X_trn, Y_trn, X_val, Y_val)]
        print(
            f"Single split: train={len(X_trn)} images (all terraces but {lbl}) "
            f"| test={lbl}({len(X_val)} images)"
        )

    if sum(len(f[4]) for f in folds) == 0:
        raise ValueError("No validation images found -- check the data paths.")

    #*Rough budget up front: a mis-set cv flag is a 3x-30x cost difference, and
    #*without this it only becomes obvious hours in. ~8 min/fit at 15 epochs
    #*(measured on a 3050) scaled by epochs, plus the threshold sweep per image.
    fit_min = 8.0 * (epochs / 15.0)
    sweep_min = sum(len(f[4]) for f in folds) * len(tuple(prob_threshs)) * 2.2 / 60.0
    per_trial = len(folds) * fit_min + sweep_min
    print(
        f"Budget: ~{per_trial:.0f} min/trial ({len(folds)} fit(s) + threshold sweep) "
        f"-> ~{per_trial * n_trials / 60:.1f} h for {n_trials} trials. "
        f"[cv={cv}]"
    )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
    )
    study.optimize(
        partial(
            objective,
            folds=folds,
            tau=tau,
            epochs=epochs,
            iou_thresh=iou_thresh,
            prob_threshs=prob_threshs,
            nms_thresh=nms_thresh,
            basedir=basedir,
            name=name,
        ),
        n_trials=n_trials,
        callbacks=[_make_progress_callback(n_trials)],
    )

    def _fmt_std(v):
        return f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"

    best = study.best_trial
    print("\n*** best trial ***")
    print(
        f"  mean_nsd_penalized (objective): {study.best_value:.4f}"
        f"  (std across {best.user_attrs.get('n_images', 'n/a')} images: "
        f"{_fmt_std(best.user_attrs.get('nsd_penalized_std'))})"
    )
    print(
        f"  mean_nsd:                        {best.user_attrs.get('mean_nsd')}"
        f"  (std across images: {_fmt_std(best.user_attrs.get('nsd_std'))})"
    )
    print(
        f"  tp/fp/fn: {best.user_attrs.get('tp')}/"
        f"{best.user_attrs.get('fp')}/{best.user_attrs.get('fn')}"
    )
    print(f"  prob_thresh (calibrated): {best.user_attrs.get('prob_thresh')}")
    print(f"  params: {study.best_params}")
    if not cv:
        #*Next step is confirming the finalists under CV, NOT training the
        #*deliverable: a single-split winner is chosen on one terrace and that
        #*ranking should be checked across terraces before anything is committed.
        print("\n  -> next: confirm_top_k(study, k=3)   (train_final comes after that)")
    return study


def confirm_top_k(
    search_study,
    k: int = 3,
    trial_numbers: list[int] | None = None,
    images_dir="data/stardist/images",
    masks_dir="data/stardist/masks",
    tau: float = 20.0,
    epochs: int = 12,
    terraces_idx=(1, 2, 3, 4, 5, 6, 7),
    iou_thresh: float = 0.5,
    prob_threshs=PROB_THRESH_GRID,
    nms_thresh: float = NMS_THRESH,
    study_name: str = "stardist_nsd_cv",
    storage: str | None = "sqlite:///models/hpo/stardist_nsd_cv.db",
    basedir: str = "models/hpo",
    name: str = "plantas_hpo",
    #*Which terrace the SEARCH held out; used only to subtract its threshold
    #*sweep from each trial's recorded duration when estimating the CV budget.
    search_test_terrace: int = 7,
    train_best: bool = False,
    train_kwargs: dict | None = None,
    #*Off by default: with only len(terraces_idx) terraces (7 here), the sample
    #*std itself is unstable (its own standard error is roughly a third of its
    #*value at n=7), and terraces differ enough in size that an unweighted
    #*mean/std over them is a rough summary, not a rigorous CI -- see the
    #*terrace-level bootstrap discussed for that. Still computed into `rows`
    #*regardless (cheap, from numbers already on hand); this only gates PRINTING
    #*it, for anyone who wants the number without the caveats attached.
    report_terrace_std: bool = False,
):
    """
    Phase 2: re-evaluate the search's best `k` configurations under
    leave-one-terrace-out CV, and report how the cheap single-split ranking held
    up across terraces.

    This is a *confirmation*, not a search. The configurations are replayed
    verbatim via `enqueue_trial`, so the sampler proposes nothing new and exactly
    `k` trials run -- which is what makes CV affordable here (k x ~53 min rather
    than n_trials x ~53 min).

    Why it is a separate study/database: a CV trial trains K models and pools NSD
    over every terrace, so its scores are not on the same scale as the
    single-split search. Mixing them in one study would corrupt both the
    reported best and the TPE model, the same way resuming the v1 study would.

    Expect the CV numbers to come in BELOW the search numbers. The search score is
    optimistic -- it is the maximum over 30 trials x |prob_threshs| evaluations
    against one terrace. A drop is normal; a change in *ranking* is the finding,
    and is exactly why this stage exists.

    Parameters
    ----------
    search_study : optuna.Study | str
        The completed single-split study, or its name (loaded from `storage`'s
        sibling if a string is given -- pass the Study to avoid ambiguity).
    k : int
        How many top configurations to confirm. 3 is a reasonable default: enough
        to catch a ranking flip, cheap enough to finish in an evening.
    train_best : bool
        False (default) -- stop after reporting, which is what you usually want:
        look at the table, decide, then call `train_final` yourself. True chains
        straight into `train_final` on the CV winner, passing its calibrated
        `prob_thresh` through. Kept opt-in because training the deliverable is a
        separate decision from measuring the candidates.
    train_kwargs : dict | None
        Extra keyword arguments forwarded to `train_final` when `train_best`.

    Returns
    -------
    (cv_study, rows) where `rows` is a list of dicts comparing, per configuration,
    the single-split score against the CV score.
    """
    if isinstance(search_study, str):
        search_study = optuna.load_study(study_name=search_study, storage=storage)

    completed = [
        t for t in search_study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    if not completed:
        raise ValueError("The search study has no completed trials to confirm.")

    #*Best first, de-duplicated: TPE often re-proposes a near-identical config,
    #*and paying ~85 min to CV the same parameters twice is pure waste.
    completed.sort(key=lambda t: t.value, reverse=True)
    if trial_numbers is not None:
        #*Hand-picked. Worth overriding top-k when the leaders are near-duplicates
        #*of each other (a converged TPE run often ends that way): spending a slot
        #*on a structurally different config tests whether the winning REGION
        #*holds up across terraces, which five jittered copies of one config
        #*cannot tell you.
        by_number = {t.number: t for t in completed}
        missing = [n for n in trial_numbers if n not in by_number]
        if missing:
            raise ValueError(
                f"trial(s) {missing} are not completed trials of the search study."
            )
        candidates = [by_number[n] for n in trial_numbers]
    else:
        candidates = completed

    top, seen = [], set()
    for t in candidates:
        key = tuple(sorted(t.params.items()))
        if key in seen:
            continue
        seen.add(key)
        top.append(t)
        if trial_numbers is None and len(top) == k:
            break

    print(f"Confirming top {len(top)} of {len(completed)} completed search trials under CV:")
    for rank, t in enumerate(top, 1):
        print(f"  {rank}. trial {t.number}  search_nsd={t.value:.4f}  {t.params}")

    Path(basedir).mkdir(parents=True, exist_ok=True)
    if storage and storage.startswith("sqlite:///"):
        Path(storage[len("sqlite:///") :]).parent.mkdir(parents=True, exist_ok=True)

    #*This stage trains too (K models per config), so it needs the same GPU
    #*setup as run_study -- without memory growth TF grabs a fixed slab up front
    #*and the fits OOM on a 4 GB card.
    quiet_logs()
    _enable_gpu_memory_growth()

    grouped = load_terraces_grouped(images_dir, masks_dir, list(terraces_idx))
    if not grouped:
        raise ValueError("No terraces with data found -- check the data paths.")
    folds = leave_one_terrace_out_folds(grouped)
    print(
        f"Leave-one-terrace-out CV: {len(folds)} folds, "
        f"{sum(len(f[4]) for f in folds)} val images. Each trial trains {len(folds)} models."
    )

    cv_study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
    )

    #*Resumable: skip configurations this CV study already holds, so an
    #*interrupted run picks up where it stopped instead of repeating fits.
    already = {
        tuple(sorted(t.params.items()))
        for t in cv_study.trials
        if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.RUNNING)
    }
    queued = 0
    for t in top:
        if tuple(sorted(t.params.items())) in already:
            print(f"  (trial {t.number}'s config already in the CV study, skipping)")
            continue
        cv_study.enqueue_trial(t.params)
        queued += 1

    if queued:
        #*Estimate each config's fit time from ITS OWN measured search duration
        #*rather than a flat average: cost scales with steps_per_epoch and
        #*batch_size, so the winners (which trend towards more steps) are the
        #*expensive ones and a flat estimate understates them badly.
        n_val_cv = sum(len(f[4]) for f in folds)
        n_search_val = len(grouped.get(search_test_terrace, ([],))[0]) or 7
        sweep_min = n_val_cv * len(tuple(prob_threshs)) * 2.2 / 60.0
        total = 0.0
        for t in top:
            if tuple(sorted(t.params.items())) in already:
                continue
            if t.datetime_start and t.datetime_complete:
                search_min = (t.datetime_complete - t.datetime_start).total_seconds() / 60.0
                #*The search trial was 1 fit + a sweep over its own val split.
                fit_min = max(search_min - n_search_val * len(tuple(prob_threshs)) * 2.2 / 60.0, 1.0)
            else:
                fit_min = 8.0 * (epochs / 15.0)
            total += len(folds) * fit_min + sweep_min
        print(
            f"Budget: ~{total / max(queued, 1):.0f} min/config "
            f"-> ~{total / 60:.1f} h for {queued} config(s), "
            f"{len(folds)} fits each."
        )
        cv_study.optimize(
            partial(
                objective,
                folds=folds,
                tau=tau,
                epochs=epochs,
                iou_thresh=iou_thresh,
                prob_threshs=prob_threshs,
                nms_thresh=nms_thresh,
                basedir=basedir,
                name=name,
            ),
            #*Exactly the enqueued configs: any surplus would make the sampler
            #*invent new ones, turning a confirmation back into a search.
            n_trials=queued,
            callbacks=[_make_progress_callback(queued)],
        )

    #*Pair each config's single-split score with its CV score.
    cv_by_params = {
        tuple(sorted(t.params.items())): t
        for t in cv_study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    }
    def _prf(tp, fp, fn):
        """Precision / recall / F1 at the matching IoU -- the same quantities
        `eval_stardist_model.eval_model` reports, so CV results can be tabulated
        next to it and next to the ellipse-rcnn pipeline."""
        if tp is None:
            return None, None, None
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        return p, r, f

    rows = []
    for t in top:
        c = cv_by_params.get(tuple(sorted(t.params.items())))
        ua = {} if c is None else c.user_attrs
        tp, fp, fn = ua.get("tp"), ua.get("fp"), ua.get("fn")
        p, r_, f1 = _prf(tp, fp, fn)
        rows.append({
            "search_trial": t.number,
            "params": t.params,
            "search_nsd": t.value,
            "cv_nsd": None if c is None else c.value,
            "cv_mean_nsd": ua.get("mean_nsd"),
            "cv_mean_assd": ua.get("mean_assd"),
            #*Per-SURVEY std, pooled over every image in every fold -- the same
            #*statistic ellipse-rcnn's headline sweep row reports (std across
            #*images, not across terraces). Already computed by objective() and
            #*saved to the trial; this was previously never read back out.
            "cv_nsd_std": ua.get("nsd_std"),
            "cv_nsd_penalized_std": ua.get("nsd_penalized_std"),
            "cv_n_images": ua.get("n_images"),
            "cv_prob_thresh": ua.get("prob_thresh"),
            "cv_tp": tp, "cv_fp": fp, "cv_fn": fn,
            "cv_precision": p, "cv_recall": r_, "cv_f1": f1,
            "per_fold": ua.get("per_fold"),
        })
    rows.sort(key=lambda r: (r["cv_nsd"] is not None, r["cv_nsd"]), reverse=True)

    fmt = lambda v, n=4: "n/a" if v is None else f"{v:.{n}f}"
    print("\n*** single-split vs leave-one-terrace-out CV ***")
    print(f"{'search#':>8} {'search_nsd':>11} {'cv_nsd':>8} {'pen_sd':>7} {'mean_nsd':>9} "
          f"{'P':>6} {'R':>6} {'F1':>6} {'prob':>5} {'tp/fp/fn':>18} {'n_img':>5}")
    for r in rows:
        det = "-" if r["cv_tp"] is None else f"{r['cv_tp']}/{r['cv_fp']}/{r['cv_fn']}"
        print(f"{r['search_trial']:>8} {r['search_nsd']:>11.4f} {fmt(r['cv_nsd']):>8} "
              f"{fmt(r['cv_nsd_penalized_std'], 3):>7} {fmt(r['cv_mean_nsd'], 3):>9} "
              f"{fmt(r['cv_precision'], 3):>6} {fmt(r['cv_recall'], 3):>6} {fmt(r['cv_f1'], 3):>6} "
              f"{fmt(r['cv_prob_thresh'], 2):>5} {det:>18} "
              f"{'n/a' if r['cv_n_images'] is None else r['cv_n_images']:>5}")
    print("  pen_sd = std of nsd_penalized ACROSS SURVEY IMAGES (pooled over all folds), "
          "matching ellipse-rcnn's reported std -- not the across-terrace std below.")

    #*Per-terrace breakdown: the pooled row cannot distinguish "mediocre
    #*everywhere" from "fine on six terraces, broken on one", and on the sibling
    #*ellipse-rcnn pipeline it was exactly this table that localised the failure.
    for r in rows:
        pf = r["per_fold"]
        if not pf:
            continue
        print(f"\n*** per-terrace breakdown (search trial {r['search_trial']}, "
              f"prob={fmt(r['cv_prob_thresh'], 2)}) ***")
        print(f"{'terrace':>8} {'nsd_pen':>8} {'pen_sd':>7} {'mean_nsd':>9} {'P':>6} {'R':>6} "
              f"{'F1':>6} {'tp/fp/fn':>16} {'n_gt':>5} {'n_img':>5}")
        per_terrace = {"nsd_penalized": [], "mean_nsd": [], "precision": [], "recall": [], "f1": []}
        #*.get(): CV runs recorded before this field existed don't have it --
        #*old `per_fold` entries fall back to "n/a" instead of a KeyError.
        any_std = any(pf[lbl].get("nsd_penalized_std") is not None for lbl in pf)
        for lbl in sorted(pf):
            v = pf[lbl]
            p, r_, f1 = _prf(v["tp"], v["fp"], v["fn"])
            mn = v.get("mean_nsd")
            mn_s = "nan" if mn is None or mn != mn else f"{mn:.3f}"
            det = f"{v['tp']}/{v['fp']}/{v['fn']}"
            n_img = v.get("n_images")
            print(f"{lbl:>8} {v['nsd_penalized']:>8.3f} {fmt(v.get('nsd_penalized_std'), 3):>7} "
                  f"{mn_s:>9} {p:>6.3f} {r_:>6.3f} {f1:>6.3f} {det:>16} {v['n_gt']:>5} "
                  f"{'n/a' if n_img is None else n_img:>5}")
            per_terrace["nsd_penalized"].append(v["nsd_penalized"])
            if mn is not None and mn == mn:
                per_terrace["mean_nsd"].append(mn)
            per_terrace["precision"].append(p)
            per_terrace["recall"].append(r_)
            per_terrace["f1"].append(f1)

        worst = min(pf, key=lambda k: pf[k]["nsd_penalized"])
        best_f = max(pf, key=lambda k: pf[k]["nsd_penalized"])
        spread = pf[best_f]["nsd_penalized"] - pf[worst]["nsd_penalized"]
        print(f"  worst {worst} ({pf[worst]['nsd_penalized']:.3f}), "
              f"best {best_f} ({pf[best_f]['nsd_penalized']:.3f}), spread {spread:.3f}")
        if not any_std:
            print("  (pen_sd/n_img: n/a -- this CV run predates per-survey std "
                  "recording; re-run confirm_top_k to get it.)")

        #*Unweighted mean +/- sample std ACROSS THE 7 TERRACES (ddof=1) -- how
        #*much performance varies terrace-to-terrace, distinct from the pooled
        #*value in the table above (which weights by each terrace's instance
        #*count, not by terrace). Reported alongside because the two answer
        #*different questions and neither should be read as the other.
        terrace_stats = {}
        for metric, vals in per_terrace.items():
            n = len(vals)
            if n == 0:
                continue
            m = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
            terrace_stats[metric] = (m, sd, n)
        r["per_terrace_stats"] = terrace_stats
        if report_terrace_std:
            print(f"  terrace mean +/- std (n={len(pf)}, unweighted, n too small for a rigorous CI):")
            for metric, (m, sd, n) in terrace_stats.items():
                sd_s = "n/a (single terrace)" if sd != sd else f"{sd:.3f}"
                print(f"    {metric:<12} {m:.3f} +/- {sd_s}")

    ranks_agree = [r["search_trial"] for r in rows] == [t.number for t in top]
    print(
        "\nRanking preserved under CV." if ranks_agree
        else "\nRANKING CHANGED under CV -- trust the CV column; the single-split "
             "winner was fit to one terrace."
    )

    if train_best:
        best_row = rows[0]
        if best_row["cv_nsd"] is None:
            raise RuntimeError("No completed CV trial to train from.")
        print(f"\ntrain_best=True -> training the deliverable on CV winner "
              f"(search trial {best_row['search_trial']})")
        train_final(
            best_row["params"],
            images_dir=images_dir,
            masks_dir=masks_dir,
            terraces_idx=terraces_idx,
            prob_thresh=best_row["cv_prob_thresh"],
            nms_thresh=nms_thresh,
            **(train_kwargs or {}),
        )
    else:
        print("\n  -> when you have chosen: train_final(rows[0]['params'], "
              "prob_thresh=rows[0]['cv_prob_thresh'])")

    return cv_study, rows


def train_final(
    best_params,
    images_dir="data/stardist/images",
    masks_dir="data/stardist/masks",
    #*Must match run_study's terraces, ST-6 included: selecting a config against
    #*7 terraces and then training the deliverable on 6 trains on less data than
    #*the search assumed.
    terraces_idx=(1, 2, 3, 4, 5, 6, 7),
    epochs: int = 40,
    name: str = "plantas_finetune_nsd",
    basedir: str = "models",
    pretrained_name: str = "2D_versatile_he",
    prob_thresh: float | None = None,
    nms_thresh: float = NMS_THRESH,
    #*Deliverable, not scratch: an existing model here cost hours, so the
    #*default preserves it as <name>.bak-<timestamp> rather than deleting.
    #*Pass "error" to refuse outright, "overwrite" only if you mean it.
    on_existing: str = "backup",
):
    """
    Train and SAVE the deployable model with the winning hyperparameters.

    The search itself keeps no usable weights: under CV each config trains K
    fold-models (each on 5/6 terraces) into a throwaway dir that is overwritten
    every fit. This retrains ONCE on all terraces with `best_params` and persists
    the result -- that's the model you actually use.

    Parameters
    ----------
    best_params : dict | optuna.Study
        Either `study.best_params` or the study itself (its `.best_params` is
        read). Expects the keys the search samples: train_learning_rate,
        train_batch_size, steps_per_epoch, augmentate_data, patch_size.
    epochs : int
        Train the final model longer than the (short) search trials -- 30-50 is
        reasonable since fine-tuning from pretrained converges fast.
    name, basedir : str
        Output location: `<basedir>/<name>/` gets StarDist's usual config.json /
        thresholds.json / weights_best.h5. Defaults to a NEW dir
        (`models/plantas_finetune_nsd`) so the existing `plantas_finetune_he` is
        left intact.

    Returns
    -------
    (model, history) from `train_stardist.finetune`. Evaluate it with
    `eval_stardist_model.eval_model` + `surface_metrics.mean_nsd_stardist` at the
    same tau, and report the bootstrap CI given the small dataset.

    Note: `finetune` holds out one image per terrace (via `split_1terrace_val`)
    for StarDist's threshold calibration, training on the rest -- so the final
    model uses essentially all labelled data.
    """
    import json

    from .train_stardist import finetune

    #*Accept a Study for either argument: pull params and the calibrated
    #*threshold off its best trial so the two can't drift apart.
    study = best_params if hasattr(best_params, "best_params") else None
    p = study.best_params if study is not None else best_params
    if prob_thresh is None and study is not None:
        prob_thresh = study.best_trial.user_attrs.get("prob_thresh")

    quiet_logs()
    _enable_gpu_memory_growth()

    print(f"Training final model '{name}' with {p} for {epochs} epochs ...")
    model, history = finetune(
        images_dir,
        masks_dir,
        augmentate_data=p["augmentate_data"],
        terraces_idx=list(terraces_idx),
        pretrained_name=pretrained_name,
        local_name=name,
        local_basedir=basedir,
        learning_rate=p["train_learning_rate"],
        epochs=epochs,
        steps_per_epoch=p["steps_per_epoch"],
        patch_size=(p["patch_size"], p["patch_size"]),
        train_batch_size=p["train_batch_size"],
        #*Pointless when we overwrite thresholds.json below with the
        #*NSD-calibrated value anyway; it just costs a validation pass.
        calibrate_thresholds=prob_thresh is None,
        on_existing=on_existing,
    )

    #*finetune() runs StarDist's own optimize_thresholds, which optimises a
    #*different criterion than NSD. Overwrite it with the threshold the search
    #*actually selected, otherwise the deployed model sits at an operating point
    #*nobody measured.
    if prob_thresh is not None:
        thresholds = {"prob": float(prob_thresh), "nms": float(nms_thresh)}
        (Path(basedir) / name).mkdir(parents=True, exist_ok=True)
        with open(Path(basedir) / name / "thresholds.json", "w") as fh:
            json.dump(thresholds, fh)
        #*StarDist's setter rebuilds the namedtuple from a MAPPING (it calls
        #*d.keys()/d.values()), so it must be handed the dict -- passing a
        #*Thresholds instance raises AttributeError.
        model.thresholds = thresholds
        print(f"  thresholds.json overwritten with NSD-calibrated {thresholds}")
    else:
        print(
            "  WARNING: no prob_thresh given -- keeping StarDist's own calibration, "
            "which is not the criterion the search optimised."
        )

    print(f"Final model saved to {basedir}/{name}/ (weights_best.h5, thresholds.json)")
    return model, history


def _main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images-dir", default="data/stardist/images")
    p.add_argument("--masks-dir", default="data/stardist/masks")
    p.add_argument("--tau", type=float, default=20.0, help="NSD boundary tolerance (px)")
    p.add_argument("--n-trials", type=int, default=30)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument(
        "--cv", action="store_true",
        help="Leave-one-terrace-out CV instead of the single held-out-terrace "
             "split. K times the cost per trial -- for confirming finalists, "
             "not for searching.",
    )
    p.add_argument(
        "--test-terrace", type=int, default=7,
        help="Terrace held out as the test set when not using --cv (default 7).",
    )
    p.add_argument(
        "--terraces", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7],
        help="Terraces to use (default: all seven, ST-6 included).",
    )
    #*Defaults MUST match run_study's: the v1 study was scored under a different
    #*objective (StarDist-calibrated thresholds, lr down to 1e-6), so resuming it
    #*would silently mix incomparable trials into the TPE model.
    p.add_argument("--study-name", default="stardist_nsd_v2")
    p.add_argument("--storage", default="sqlite:///models/hpo/stardist_nsd_v2.db")
    p.add_argument(
        "--stage", choices=("search", "confirm"), default="search",
        help="search = stage 1 (single-split HPO). confirm = stage 2 "
             "(leave-one-terrace-out CV over the search's top --k configs). "
             "Training the deliverable stays a separate, explicit call.",
    )
    p.add_argument("--k", type=int, default=3, help="Configs to confirm when --stage confirm.")
    args = p.parse_args()

    if args.stage == "confirm":
        search = optuna.load_study(study_name=args.study_name, storage=args.storage)
        confirm_top_k(
            search,
            k=args.k,
            images_dir=args.images_dir,
            masks_dir=args.masks_dir,
            tau=args.tau,
            epochs=args.epochs,
            terraces_idx=tuple(args.terraces),
        )
        return

    # print(args.cv)
    run_study(
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        tau=args.tau,
        n_trials=args.n_trials,
        epochs=args.epochs,
        terraces_idx=tuple(args.terraces),
        cv=args.cv,
        test_terrace=args.test_terrace,
        study_name=args.study_name,
        storage=args.storage,
    )


if __name__ == "__main__":
    _main()

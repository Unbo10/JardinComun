"""
finetune_stardist_he.py

Fine-tunes StarDist's pretrained '2D_versatile_he' model on plant instance
label images produced by coco_to_stardist.py.

There is no dedicated fine-tuning script in the StarDist repo. This follows
the approach documented by StarDist's maintainer in
https://github.com/stardist/stardist/issues/127 : from_pretrained() caches
an ordinary on-disk model directory (found via model.logdir); copy it
locally, reload it as a normal model, and continue training with .train().

Architecture-defining fields (n_rays, grid, n_channel_in, backbone depth)
are fixed once the pretrained weights are loaded and are NOT changed here.
Only training-time hyperparameters (learning rate, epochs, patch size,
augmenter) are adjusted.
"""

import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import tifffile
from csbdeep.utils import normalize
from stardist.models import StarDist2D


def load_pretrained_as_local_copy(pretrained_name="2D_versatile_he",
                                   local_name="plantas_finetune_he",
                                   local_basedir="models",
                                   on_existing: str = "backup") -> StarDist2D:
    """
    Downloads (or reuses the cached) pretrained model, copies its directory
    to a local writable location, and reloads it as a plain StarDist2D model
    ready for continued training.

    The destination must start from a clean copy of the pretrained weights --
    reusing a previous run's directory would silently resume from those weights
    instead, which for a hyperparameter search means every trial after the first
    starts somewhere different.

    `on_existing` decides what happens when the destination already holds a
    trained model, because that is worth hours and the right answer differs by
    caller:

      "backup"    (default) move it to `<name>.bak-<timestamp>` and carry on.
                  Nothing is ever lost; safe for deliverable models.
      "overwrite" delete it. Correct ONLY for throwaway directories that are
                  rewritten every fit, e.g. the HPO scratch dir -- otherwise
                  backups would pile up one per fit.
      "error"     refuse and raise, leaving the directory untouched.
    """
    if on_existing not in ("backup", "overwrite", "error"):
        raise ValueError(
            f"on_existing must be 'backup', 'overwrite' or 'error'; got {on_existing!r}"
        )

    tmp_model = StarDist2D.from_pretrained(pretrained_name)
    src_dir = Path(tmp_model.logdir)

    dest_dir = Path(local_basedir) / local_name
    dest_dir.parent.mkdir(parents=True, exist_ok=True)

    if dest_dir.exists():
        #*Only trained weights are worth protecting; a bare copy of the
        #*pretrained model carries no work and is not worth a backup.
        has_weights = any(dest_dir.glob("weights_*.h5"))
        if on_existing == "error" and has_weights:
            raise FileExistsError(
                f"{dest_dir} already contains a trained model. Move it aside, "
                f"choose a different `name`, or pass on_existing='backup'."
            )
        if on_existing == "backup" and has_weights:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = dest_dir.with_name(f"{dest_dir.name}.bak-{stamp}")
            shutil.move(str(dest_dir), str(backup))
            print(f"Existing model preserved as {backup}")
        else:
            shutil.rmtree(dest_dir)

    shutil.copytree(src_dir, dest_dir)

    #*config=None -> load config.json and weights from the local copy
    model = StarDist2D(None, name=local_name, basedir=str(local_basedir))
    return model


def _load_image_mask(img_path, mask_path):
    """Reads one (image, mask) tif pair and percentile-normalizes the image
    (recommended by the lib, and done using the same lib as they show in the
    README's example)."""
    axis_norm = (0, 1)  #*normalize each RGB channel independently over H,W
    img = tifffile.imread(img_path).astype(np.float32)
    lbl = tifffile.imread(mask_path)
    return normalize(img, 1, 99.8, axis=axis_norm), lbl


def load_split(images_dir, masks_dir):
    """
    Loads a matched image/mask split written by ls_to_stardist.py
    (same stem in images/ and masks/).
    """
    images_dir, masks_dir = Path(images_dir), Path(masks_dir)

    X, Y, names = [], [], []
    for img_path in sorted(images_dir.rglob("*.tif")):
        rel = img_path.relative_to(images_dir)
        mask_path = masks_dir / rel
        if not mask_path.exists():
            print(f"WARNING: no mask for {img_path.name}, skipping")
            continue
        x, y = _load_image_mask(img_path, mask_path)
        X.append(x)
        Y.append(y)
        names.append(img_path.stem)
    return X, Y, names


def augmenter(img, lbl):
    """
    Geometric transforms applied identically to image and label (label
    stays integer-valued, no interpolation artifacts since these are
    axis-aligned rot90/flip, not arbitrary-angle rotation).
    Photometric transforms (brightness/contrast) touch only the image.
    """
    if np.random.rand() < 0.5:
        k = np.random.randint(1, 4)
        img, lbl = np.rot90(img, k), np.rot90(lbl, k)
    if np.random.rand() < 0.5:
        img, lbl = np.flip(img, axis=0), np.flip(lbl, axis=0)
    if np.random.rand() < 0.5:
        img, lbl = np.flip(img, axis=1), np.flip(lbl, axis=1)
    if np.random.rand() < 0.5:
        img = img * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.05, 0.05)
        img = np.clip(img, 0, 1).astype(np.float32)
    return img, lbl

def split_1terrace_val(images_dir: Path | str = "data/stardist/images", masks_dir: Path | str = "data/stardist/masks", terraces_idx: list[int] = [1, 2, 3, 4, 5, 6, 7]) -> tuple[list, list, list, list]:
    """
    Holds out the last image (by sorted filename) of each terrace as
    validation, training on the rest. Returns loaded/normalized (X, Y)
    arrays, not raw paths.
    """
    X_trn, Y_trn, X_val, Y_val = [], [], [], []
    for idx in terraces_idx:
        img_folder = Path(images_dir) / f"ST-{idx}"
        mask_folder = Path(masks_dir) / f"ST-{idx}"
        img_paths = sorted(img_folder.glob("*.tif"))
        for i, img_path in enumerate(img_paths):
            mask_path = mask_folder / img_path.name
            if not mask_path.exists():
                print(f"WARNING: no mask for {img_path}, skipping")
                continue
            x, y = _load_image_mask(img_path, mask_path)
            if i == len(img_paths) - 1:
                X_val.append(x)
                Y_val.append(y)
            else:
                X_trn.append(x)
                Y_trn.append(y)

    return X_trn, Y_trn, X_val, Y_val

def finetune(images_dir: Path | str, masks_dir: Path | str,
             augmentate_data: bool = False,
             terraces_idx: list[int] = [1, 2, 3, 4, 5, 6, 7],
             pretrained_name: str="2D_versatile_he",
             local_name: str="plantas_finetune_he",
             local_basedir: str="models",
             learning_rate: float=3e-5,     # well below the shipped 3e-4 default;
                                      # a starting point, not a documented value
             epochs: int=20,
             steps_per_epoch: int=100,
             patch_size: tuple=(512, 512), # matches 2D_versatile_he's own training patch size
             train_batch_size: int=2, # 2D_versatile_he's own default (8) is too much for small GPUs
             calibrate_thresholds: bool=True, # False when the caller supplies its own prob_thresh
             on_existing: str="backup"): # what to do if <local_basedir>/<local_name> already holds a model
    #*Enable memory growth. Otherwise, it allocates ~half of the total space
    #*of the GPU, which is not enough to run the training
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    X_trn, Y_trn, X_val, Y_val = split_1terrace_val(images_dir, masks_dir, terraces_idx) #*raw img -> X and masks -> Y
    print(f"train: {len(X_trn)} images | val: {len(X_val)} images")

    model = load_pretrained_as_local_copy(
        pretrained_name, local_name, local_basedir, on_existing=on_existing
    )

    model.config.train_learning_rate = learning_rate
    model.config.train_epochs = epochs
    model.config.train_steps_per_epoch = steps_per_epoch
    model.config.train_patch_size = list(patch_size)
    model.config.train_batch_size = train_batch_size

    print("Starting continued training. Sanity check: the first epoch's "
          "loss should look like a smooth continuation (low, stable), "
          "not a random-init spike -- if it spikes, the weights likely "
          "didn't load correctly.")

    if augmentate_data:
        history = model.train(X_trn, Y_trn, validation_data=(X_val, Y_val), augmenter=augmenter)
    else:
        history = model.train(X_trn, Y_trn, validation_data=(X_val, Y_val), augmenter=None)

    #*Post-training calibration: picks prob/nms by StarDist's own detection
    #*criterion and writes them to thresholds.json. Skip it when the caller
    #*already has a threshold calibrated against the metric it actually cares
    #*about (hpo_stardist sweeps prob_thresh against NSD) -- otherwise this runs
    #*a full prediction pass over the validation set, which costs 10-15 min on a
    #*model that detects a lot, only for the result to be overwritten.
    if calibrate_thresholds:
        model.optimize_thresholds(X_val, Y_val)

    return model, history


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images_dir")
    p.add_argument("masks_dir")
    p.add_argument("--terraces_idx", default=[1, 2, 3, 4, 5, 6, 7])
    p.add_argument("--augmentate", default=False)
    p.add_argument("--basedir", default="models")
    p.add_argument("--name", default="plantas_finetune_he")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--steps-per-epoch", type=int, default=100)
    p.add_argument("--train-batch-size", type=int, default=4)
    args = p.parse_args()

    finetune(args.images_dir, args.masks_dir,
            terraces_idx=args.terraces_idx,
            augmentate_data=args.augmentate,
            local_name=args.name, local_basedir=args.basedir,
            learning_rate=args.lr, epochs=args.epochs,
            steps_per_epoch=args.steps_per_epoch,
            train_batch_size=args.train_batch_size)
# Instance segmentation and time-tracking *frailejones* seedlings

## `jc` lib dependencies
dependencies = [
    "numpy>=2.4.6",
    "scipy>=1.18.0",
    "scikit-image>=0.26.0",
    "tifffile>=2026.7.14",
    "imageio>=2.37.3",
    "matplotlib>=3.11.0",
    "pandas>=3.0.3",
    "tensorflow>=2.21.0",
    "stardist>=0.9.2",
    "csbdeep>=0.8.2",
]

## Instance segmentation task

### Ellipse RCNN

- Added `core/parser.py` to parse from LabelStudio's JSON format to a dictionary of terraces, images and annotations of pots and plants (in that order's hierarchy).
- Added `data/garden.py`, where a dataset and a module were created to admit the format returned to the parser while still being able to initialize a pre-trained model from the library.

### StarDist

Add `jc/train_stardist.py` and `jc/eval_stardist_model.py` to fine-tune a pre-trained 2D stardist model and evaluate it in the metrics of interest while making sure the predictions are fitted into their convex hulls, respectively. Also, some libraries (I believe `cuda` and `tf`) where adjusted to make everything compatible and run it all in the GPU.

### SAM2

Install it pointing the tmp/ directory somewhere diferent than the tmp/ partition (in case it is too small, e.g., 5GB weren't enough).

> Idea: Report use of SAM2 to annotate the leaves directly, i.e., the minimum non-convex polygon that bets fits each seedling (predictions without convex hull).
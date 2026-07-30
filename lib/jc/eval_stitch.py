"""Score stitched per-crop predictions against the hand-drawn Label Studio polygons.

Answers one question: is a prompted, zero-shot model already good enough on these
terraces, or is fine-tuning worth the effort?

Three numbers per pot. `iou` alone cannot tell the two failure modes apart, so
it is split into the pair either side of it:

- `iou`        agreement overall: intersection / union.
- `coverage`   intersection / annotation area. How much of the plant was found.
               Low means the prediction MISSED part of it.
- `precision`  intersection / prediction area. How much of the prediction is
               really plant. Low means the prediction GRABBED EXTRA -- soil, or
               a neighbouring plant's leaves.

A mediocre `iou` is ambiguous on its own; `coverage` and `precision` say which
way it went, and they call for opposite fixes (mask threshold vs prompt).

Note on the annotations: the Label Studio plant polygons in this project are
coarse 5-9 click blobs and are already convex, so comparing them against the
convex hulls that `stitch.py` produces is like-for-like. There is no non-convex
detail in the ground truth to lose. That also caps how high these scores can go
-- the annotation is itself a rough approximation of the plant.

Deliberately free of stardist and skimage so it imports without the optional deps.
"""
from pathlib import Path as FilePath

import numpy as np

from .labels import Plant
from .split_images import Crop
from .stitch import Polygon, polygon_to_mask

def polygon_iou(poly_a: Polygon, poly_b: Polygon) -> tuple[float, float, float]:
    """Compare two (x, y) polygons: (iou, coverage_of_b, precision_of_a).

    `coverage` is how much of `poly_b` (the truth) sits inside `poly_a`, and
    `precision` is how much of `poly_a` (the prediction) sits inside `poly_b`.
    They fail in opposite directions, which is why both are returned.

    Rasterized over only the union bounding box, so cost scales with the plants
    rather than with the terrace photo.
    """
    a: np.ndarray = np.asarray(poly_a, dtype=np.float64)
    b: np.ndarray = np.asarray(poly_b, dtype=np.float64)
    x0: int = int(np.floor(min(a[:, 0].min(), b[:, 0].min())))
    y0: int = int(np.floor(min(a[:, 1].min(), b[:, 1].min())))
    x1: int = int(np.ceil(max(a[:, 0].max(), b[:, 0].max())))
    y1: int = int(np.ceil(max(a[:, 1].max(), b[:, 1].max())))
    shape: tuple[int, int] = (y1 - y0 + 1, x1 - x0 + 1)
    mask_a: np.ndarray = polygon_to_mask(poly_a, (x0, y0), shape)
    mask_b: np.ndarray = polygon_to_mask(poly_b, (x0, y0), shape)
    intersection: int = int(np.count_nonzero(mask_a & mask_b))
    union: int = int(np.count_nonzero(mask_a | mask_b))
    area_a: int = int(np.count_nonzero(mask_a))
    area_b: int = int(np.count_nonzero(mask_b))
    iou: float = intersection / union if union else 0.0
    coverage: float = intersection / area_b if area_b else 0.0
    precision: float = intersection / area_a if area_a else 0.0
    return iou, coverage, precision

def hull_of_polygon(polygon: Polygon) -> Polygon:
    """Convex hull of an (x, y) polygon, for like-for-like comparison with a predicted hull."""
    from scipy.spatial import ConvexHull, QhullError

    points: np.ndarray = np.asarray(polygon, dtype=np.float64)
    if len(points) < 3:
        return list(map(tuple, points))
    try:
        hull: ConvexHull = ConvexHull(points)
    except QhullError:
        return list(map(tuple, points))
    return [(float(x), float(y)) for x, y in points[hull.vertices]]

def match_plants_to_pots(crops: list[Crop], plants: list[Plant]) -> list[Plant | None]:
    """Pair each crop's pot with the annotated plant growing in it, or None.

    Greedy nearest-centroid, closest pair first, one plant per pot. A plant whose
    centroid falls outside its candidate crop is never matched -- on a dense
    terrace the nearest centroid to a pot can belong to the neighbour.
    """
    centroids: np.ndarray = np.array(
        [np.asarray(plant.abs_vertices, dtype=np.float64).mean(axis=0) for plant in plants]
    )
    pairs: list[tuple[float, int, int]] = []
    for crop_idx, crop in enumerate(crops):
        pot = crop.pot
        for plant_idx, (px, py) in enumerate(centroids):
            in_crop: bool = (
                crop.left <= px < crop.left + crop.image.width
                and crop.top <= py < crop.top + crop.image.height
            )
            if not in_crop:
                continue
            distance: float = float(np.hypot(px - pot.x_center_abs, py - pot.y_center_abs))
            pairs.append((distance, crop_idx, plant_idx))
    matched: list[Plant | None] = [None] * len(crops)
    used_crops: set[int] = set()
    used_plants: set[int] = set()
    for _, crop_idx, plant_idx in sorted(pairs):
        if crop_idx in used_crops or plant_idx in used_plants:
            continue
        matched[crop_idx] = plants[plant_idx]
        used_crops.add(crop_idx)
        used_plants.add(plant_idx)
    return matched

def evaluate_stitched(
    polygons: list[Polygon | None],
    crops: list[Crop],
    plants: list[Plant],
    show: bool = True,
):
    """Per-pot scores for stitched predictions against the annotated plants.

    Returns a DataFrame with one row per crop: `iou`, `coverage` (how much of the
    plant was found) and `precision` (how much of the prediction is really plant).
    """
    import pandas as pd

    matched: list[Plant | None] = match_plants_to_pots(crops, plants)
    rows: list[dict] = []
    for idx, (crop, polygon, plant) in enumerate(zip(crops, polygons, matched)):
        #*Label Studio leaves these blank when the text sub-task was skipped, so
        #*fall back to the pot's index -- the row must stay identifiable either way
        collection = getattr(crop.pot, "collection_id", None) or "-"
        slot = getattr(crop.pot, "slot_id", None) or f"#{idx}"
        row: dict = {
            "pot": idx,
            "collection": collection,
            "slot": slot,
            "origin": crop.origin,
            "predicted": polygon is not None,
            "annotated": plant is not None,
            "iou": np.nan,
            "coverage": np.nan,
            "precision": np.nan,
        }
        if polygon is not None and plant is not None:
            truth: Polygon = [tuple(v) for v in plant.abs_vertices]
            row["iou"], row["coverage"], row["precision"] = polygon_iou(polygon, truth)
        rows.append(row)
    df = pd.DataFrame(rows)

    if show:
        scored = df.dropna(subset=["iou"])
        print(f"pots: {len(df)}   predicted: {int(df.predicted.sum())}   "
              f"annotated: {int(df.annotated.sum())}   scored: {len(scored)}")
        if len(scored):
            print(f"\n{'':14}{'mean':>8}{'median':>8}{'p10':>8}")
            for col in ("iou", "coverage", "precision"):
                values = scored[col]
                print(f"{col:<14}{values.mean():>8.3f}{values.median():>8.3f}"
                      f"{values.quantile(0.10):>8.3f}")
            for threshold in (0.5, 0.7, 0.9):
                frac = (scored["iou"] >= threshold).mean()
                print(f"iou >= {threshold}: {frac:.0%}")
            #*Split the bad pots by which way they went -- the fixes are different
            bad = scored[scored["iou"] < 0.5]
            missed = bad[bad["coverage"] < bad["precision"]]
            grabbed = bad[bad["coverage"] >= bad["precision"]]
            print(f"\nbelow iou 0.5: {len(bad)}  "
                  f"({len(missed)} missed part of the plant, {len(grabbed)} grabbed extra)")
            worst = scored.nsmallest(5, "iou")[
                ["collection", "slot", "origin", "iou", "coverage", "precision"]
            ]
            print(f"\nworst 5 by iou (inspect these crops):\n{worst.to_string(index=False)}")
    return df

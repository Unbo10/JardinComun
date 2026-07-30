"""Build SAM-style point/box prompts from a pot's ellipse.

The pot ellipse is hand-labelled, so it is a reliable statement about where the
plant is -- but not about how big it is. Plants routinely sit well inside their
pot, and just as routinely spill out over the rim, so ellipse geometry alone
cannot say which pixels are plant.

That makes purely geometric prompts unsafe in both directions: a positive point
at half-radius lands on bare soil when the plant is small, and a negative point
past the rim lands on a leaf when the plant has overflowed. Either one teaches
the model the opposite of what was intended.

So when a crop image is supplied, every candidate point is checked against the
pixel under it before being used:

- positives only where the pixel is vegetation;
- negatives only where it is not -- pot rim (the light blue and black-grey
  plastic) or soil, whether that soil lies inside the ellipse or outside it.

Vegetation is detected with excess green (ExG = 2G - R - B), the standard index
for separating plants from soil in RGB crop photography. It also reads the pot
rim as non-plant for free: light blue scores negative on ExG because blue is
subtracted, and neutral greys score near zero.
"""
import numpy as np

#*(dx, dy) unit steps: top, left, right, bottom, then the diagonals
CARDINALS: tuple[tuple[float, float], ...] = ((0, -1), (-1, 0), (1, 0), (0, 1))
DIAGONALS: tuple[tuple[float, float], ...] = (
    (-0.7071, -0.7071), (0.7071, -0.7071), (-0.7071, 0.7071), (0.7071, 0.7071),
)

def excess_green(image: np.ndarray) -> np.ndarray:
    """ExG = 2G - R - B as a float array. High on vegetation, low on soil and pot."""
    rgb: np.ndarray = np.asarray(image, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"expected an (H, W, 3) RGB image, got shape {rgb.shape}")
    return 2.0 * rgb[:, :, 1] - rgb[:, :, 0] - rgb[:, :, 2]

def _patch_median(values: np.ndarray, x: float, y: float, radius: int = 2) -> float | None:
    """Median of `values` in a small window around (x, y), or None if out of bounds.

    A single pixel is too noisy to decide plant-vs-soil on: leaf shadows and
    specks of grit both flip it. The window costs nothing and steadies it.
    """
    height: int = values.shape[0]
    width: int = values.shape[1]
    col: int = int(round(x))
    row: int = int(round(y))
    if not (0 <= col < width and 0 <= row < height):
        return None
    y0: int = max(0, row - radius)
    y1: int = min(height, row + radius + 1)
    x0: int = max(0, col - radius)
    x1: int = min(width, col + radius + 1)
    return float(np.median(values[y0:y1, x0:x1]))

def ellipse_prompt(
    ellipse: tuple[float, float, float, float],
    image=None,
    simple: bool = False,
    inner: float = 0.5,
    outer: float = 1.2,
    box_scale: float = 1.0,
    negatives: bool = True,
    shape: tuple[int, int] | None = None,
    green_threshold: float = 10.0,
    max_positives: int = 5,
    max_negatives: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(point_coords, point_labels, box) for one crop-local ellipse.

    `ellipse` is (cx, cy, rx, ry) in the crop's own coordinates.

    `simple=True` reproduces the original prompt exactly: the centre alone,
    labelled 1, plus the box. Useful as the baseline to measure against.

    Pass `image` (the crop, as PIL or an (H, W, 3) array) to enable colour
    vetting, which is what makes the extra points safe -- see the module
    docstring. Without it, points are placed on geometry alone: positives at
    `inner` x radius and negatives at `outer` x radius, which is only correct
    when the plant fills its pot and no further.

    `shape` is the crop's (height, width), used to drop points that fall outside
    it. Redundant when `image` is given, since its shape is used instead.
    """
    cx: float = ellipse[0]
    cy: float = ellipse[1]
    rx: float = ellipse[2]
    ry: float = ellipse[3]
    box: np.ndarray = np.array(
        [cx - rx * box_scale, cy - ry * box_scale, cx + rx * box_scale, cy + ry * box_scale],
        dtype=np.float32,
    )

    if simple:
        return (
            np.array([[cx, cy]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            box,
        )

    if image is None:
        return _geometric_prompt(ellipse, inner, outer, negatives, shape, box)
    return _colour_prompt(
        ellipse, image, inner, outer, negatives, green_threshold,
        max_positives, max_negatives, box,
    )

def _geometric_prompt(ellipse, inner, outer, negatives, shape, box):
    """Points from ellipse geometry alone, with no look at the pixels."""
    cx, cy, rx, ry = ellipse
    coords: list[tuple[float, float]] = [(cx, cy)]
    labels: list[int] = [1]
    for dx, dy in CARDINALS:
        coords.append((cx + dx * rx * inner, cy + dy * ry * inner))
        labels.append(1)
    if negatives:
        for dx, dy in CARDINALS:
            coords.append((cx + dx * rx * outer, cy + dy * ry * outer))
            labels.append(0)
    points: np.ndarray = np.array(coords, dtype=np.float32)
    point_labels: np.ndarray = np.array(labels, dtype=np.int32)
    if shape is not None:
        inside: np.ndarray = (
            (points[:, 0] >= 0) & (points[:, 0] < shape[1])
            & (points[:, 1] >= 0) & (points[:, 1] < shape[0])
        )
        points, point_labels = points[inside], point_labels[inside]
    return points, point_labels, box

def _colour_prompt(
    ellipse, image, inner, outer, negatives, green_threshold,
    max_positives, max_negatives, box,
):
    """Points chosen by geometry, then kept or dropped based on the pixel under them."""
    cx, cy, rx, ry = ellipse
    exg: np.ndarray = excess_green(image)

    #*Candidate positives: rings well inside the ellipse, where the plant should be
    positive_candidates: list[tuple[float, float, float]] = []
    for scale in (inner * 0.6, inner, inner * 1.4):
        for dx, dy in CARDINALS + DIAGONALS:
            x: float = cx + dx * rx * scale
            y: float = cy + dy * ry * scale
            greenness: float | None = _patch_median(exg, x, y)
            if greenness is not None and greenness > green_threshold:
                positive_candidates.append((greenness, x, y))

    #*Candidate negatives, kept in two groups. Soil and pot plastic score almost
    #*identically on ExG, so ranking them together lets ties decide the split and
    #*one group can shut the other out entirely -- they are quota'd instead.
    #*Both are needed: an overflowing plant leaves bare soil only inside the
    #*ellipse, an under-filling one leaves it only outside.
    inside_candidates: list[tuple[float, float, float]] = []
    outside_candidates: list[tuple[float, float, float]] = []
    for scale in (inner, inner * 1.5, 1.0, outer, outer * 1.25):
        for dx, dy in CARDINALS + DIAGONALS:
            x = cx + dx * rx * scale
            y = cy + dy * ry * scale
            greenness = _patch_median(exg, x, y)
            if greenness is None or greenness > green_threshold:
                continue
            #*Scale is measured in ellipse radii, so <= 1 is inside the rim
            (inside_candidates if scale <= 1.0 else outside_candidates).append((greenness, x, y))

    coords: list[tuple[float, float]] = []
    labels: list[int] = []

    #*Anchor on the centre when it is actually plant, else on the greenest candidate:
    #*an off-centre plant would otherwise be anchored onto soil
    centre_green: float | None = _patch_median(exg, cx, cy)
    if centre_green is not None and centre_green > green_threshold:
        coords.append((cx, cy))
        labels.append(1)
    elif positive_candidates:
        _, x, y = max(positive_candidates)
        coords.append((x, y))
        labels.append(1)
        positive_candidates = [c for c in positive_candidates if (c[1], c[2]) != (x, y)]

    #*Greenest first: most certainly plant
    for _, x, y in sorted(positive_candidates, reverse=True)[: max(0, max_positives - len(coords))]:
        coords.append((x, y))
        labels.append(1)

    #*A prompt of negatives alone tells SAM what to avoid and nothing to find, so
    #*guarantee an anchor even on a crop where no pixel passed the green test
    if 1 not in labels:
        coords.insert(0, (cx, cy))
        labels.insert(0, 1)

    if negatives:
        #*Split the budget across both rings, then let whichever has spare
        #*candidates take up the slack. Least green first within each: those are
        #*most certainly pot plastic or soil.
        half: int = max_negatives // 2
        inside_picked = sorted(inside_candidates)[:half]
        outside_picked = sorted(outside_candidates)[: max_negatives - len(inside_picked)]
        if len(inside_picked) + len(outside_picked) < max_negatives:
            spare: int = max_negatives - len(inside_picked) - len(outside_picked)
            remaining = sorted(inside_candidates)[len(inside_picked) : len(inside_picked) + spare]
            inside_picked = inside_picked + remaining
        for _, x, y in inside_picked + outside_picked:
            coords.append((x, y))
            labels.append(0)

    if not coords: #*nothing passed vetting, fall back to the bare centre
        coords.append((cx, cy))
        labels.append(1)
    return (
        np.array(coords, dtype=np.float32),
        np.array(labels, dtype=np.int32),
        box,
    )

def pick_mask(
    masks: np.ndarray,
    scores: np.ndarray,
    ellipse: tuple[float, float, float, float],
    max_area_ratio: float = 1.3,
) -> int:
    """Index of the best mask when `multimask_output=True` returned several.

    SAM's own score ranks by predicted IoU, which does not know that a plant
    cannot be much larger than its pot. Masks bigger than `max_area_ratio` x the
    ellipse area are dropped first -- those are the ones that swallowed the pot
    or a neighbour -- and the highest-scoring survivor wins. If every candidate
    is too big, fall back to the smallest, since over-grabbing is the failure
    mode the area cap exists to catch.
    """
    areas: np.ndarray = np.array([int(np.count_nonzero(m)) for m in masks], dtype=np.float64)
    ellipse_area: float = float(np.pi * ellipse[2] * ellipse[3])
    allowed: np.ndarray = areas <= ellipse_area * max_area_ratio
    if not allowed.any():
        return int(areas.argmin())
    candidate_scores: np.ndarray = np.where(allowed, np.asarray(scores, dtype=np.float64), -np.inf)
    return int(candidate_scores.argmax())

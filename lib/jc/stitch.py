"""Wire per-crop predictions back onto the full image they came from.

`split()` cuts one box per pot so a model can be prompted on a single plant at
a time; this module does the inverse. Each crop-local mask becomes a convex
hull polygon, translated by its crop origin into full-image coordinates.

Output is polygons, not a label raster: neighbouring plants' leaves overlap,
and a raster holds one label per pixel, so it would force one plant to win.
Vertices are (x, y) to match `Plant.abs_vertices`.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import label as connected_components
from scipy.spatial import ConvexHull, QhullError
from skimage.measure import approximate_polygon, find_contours

from .split_images import Crop

Polygon = list[tuple[float, float]]

def mask_to_hull_polygon(mask: np.ndarray) -> Polygon | None:
    """Convex hull of a boolean mask, as (x, y) vertices in the mask's own frame.

    Returns None for masks too small or too degenerate to have a hull (fewer
    than 3 pixels, or all pixels collinear).

    The hull is taken over pixel indices rather than pixel corners, so the
    polygon sits up to half a pixel inside the true mask boundary.
    """
    rows, cols = np.nonzero(mask) #*rows are y, cols are x
    if rows.size < 3:
        return None
    points: np.ndarray = np.column_stack((cols, rows)).astype(np.float64) #*(x, y)
    try:
        hull: ConvexHull = ConvexHull(points)
    except QhullError:
        #*Every pixel on one line: a zero-area hull is not a usable polygon
        return None
    #*hull.vertices comes out counter-clockwise for 2D input, so it is already a simple polygon
    return [(float(x), float(y)) for x, y in points[hull.vertices]]

def simplify_polygon(
    polygon: Polygon, max_vertices: int = 12, tol_bounds: tuple[float, float] = (0.05, 200.0),
    iters: int = 25,
) -> Polygon:
    """
    Reduce `polygon` to at most `max_vertices` points via Douglas-Peucker
    (`skimage.measure.approximate_polygon`), binary-searching the tolerance for
    the SMALLEST value that still meets the budget -- i.e. the loosest
    simplification, and therefore the best shape fidelity, available at that
    vertex count. Coordinate order is irrelevant (Euclidean distance only), so
    this works on both (x, y) and (row, col) polygons.

    Ground-truth `Plant` polygons in this dataset already have very few
    vertices (median 6, p99 11, max 16 across 1488 annotated plants), so
    `max_vertices=12` keeps predicted polygons in the same complexity range a
    human annotator actually draws in, rather than the ~30-1000 vertices a
    model or a raw mask contour produces.

    Already-simple input (len(polygon) <= max_vertices, true for the vast
    majority of real annotations) is returned unchanged -- no search, no
    needless smoothing of a polygon that wasn't the problem.
    """
    if max_vertices < 3:
        raise ValueError(f"a polygon needs >= 3 vertices; got max_vertices={max_vertices}")
    pts = np.asarray(polygon, dtype=np.float64)
    if len(pts) <= max_vertices:
        return polygon

    lo, hi = tol_bounds
    #*Tolerance is monotonic in practice (higher tolerance -> fewer or equal
    #*vertices), but grow `hi` first in case the default upper bound doesn't
    #*undershoot the budget for an unusually large/complex polygon.
    while len(approximate_polygon(pts, tolerance=hi)) > max_vertices:
        hi *= 2
        if hi > 1e6:  #*pathological input; stop rather than loop forever
            break

    best = approximate_polygon(pts, tolerance=hi)
    for _ in range(iters):
        mid = (lo + hi) / 2
        simplified = approximate_polygon(pts, tolerance=mid)
        if len(simplified) <= max_vertices:
            best, hi = simplified, mid
        else:
            lo = mid
    return [(float(x), float(y)) for x, y in best]


def mask_to_simplified_polygon(mask: np.ndarray, max_vertices: int = 12) -> Polygon | None:
    """
    Boolean mask -> its boundary contour (marching squares) -> simplified to at
    most `max_vertices` points via `simplify_polygon`. The un-hulled counterpart
    to `mask_to_hull_polygon`: this follows concavities (a lobed leaf outline)
    instead of flattening them into a convex boundary.

    Returns None for masks with no traceable boundary (empty, or too small for
    `find_contours` to close a contour on).
    """
    contours = find_contours(mask.astype(np.float64), level=0.5)
    if not contours:
        return None
    contour = max(contours, key=len)  #*(row, col) = (y, x); largest in case of noise islands
    if len(contour) < 3:
        return None
    polygon = [(float(x), float(y)) for y, x in contour]  #*-> (x, y), this module's convention
    return simplify_polygon(polygon, max_vertices=max_vertices)


def largest_component_containing(mask: np.ndarray, x: float, y: float) -> np.ndarray:
    """Keep only one connected blob of `mask`: the one under (x, y), else the largest.

    Worth doing before hulling. A prediction that includes speckle or a piece of
    a neighbouring plant produces disconnected blobs, and their common hull
    balloons out to cover the empty space between them.
    """
    labelled: np.ndarray
    n_components: int
    labelled, n_components = connected_components(mask)
    if n_components <= 1:
        return mask.astype(bool)
    row: int = int(round(y))
    col: int = int(round(x))
    target: int = 0
    if 0 <= row < labelled.shape[0] and 0 <= col < labelled.shape[1]:
        target = int(labelled[row, col])
    if target == 0:
        #*The point landed on background, so fall back to the biggest blob
        sizes: np.ndarray = np.bincount(labelled.ravel())
        sizes[0] = 0 #*never pick the background
        target = int(sizes.argmax())
    return labelled == target

def crop_polygon_to_full(polygon: Polygon, origin: tuple[int, int]) -> Polygon:
    """Translate a crop-local polygon into full-image coordinates.

    A pure shift: cropping never resizes, so only the origin changes.
    """
    left: int = origin[0]
    top: int = origin[1]
    return [(x + left, y + top) for x, y in polygon]

def stitch_predictions(
    crops: list[Crop],
    masks: list[np.ndarray],
    mask_index: int = 0,
    isolate_component: bool = True,
) -> list[Polygon | None]:
    """One full-image convex hull polygon per crop, index-aligned with `crops`.

    `masks[i]` is the prediction for `crops[i]`, either (H, W) or (n_masks, H, W)
    in which case `mask_index` picks one. Entries are None where the mask was
    empty or degenerate, so the correspondence with `crops` is never broken by
    a dropped element.
    """
    if len(crops) != len(masks):
        raise ValueError(f"got {len(crops)} crops but {len(masks)} masks")
    polygons: list[Polygon | None] = []
    for idx, (crop, mask) in enumerate(zip(crops, masks)):
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = mask[mask_index]
        mask = mask.astype(bool)
        expected: tuple[int, int] = (crop.image.height, crop.image.width)
        #*A transposed mask still hulls fine and silently yields wrong coordinates, so check
        if mask.shape != expected:
            raise ValueError(
                f"mask {idx} has shape {mask.shape}, expected {expected} to match its crop"
            )
        if isolate_component:
            mask = largest_component_containing(mask, crop.ellipse[0], crop.ellipse[1])
        polygon: Polygon | None = mask_to_hull_polygon(mask)
        polygons.append(None if polygon is None else crop_polygon_to_full(polygon, crop.origin))
    return polygons

def polygon_to_mask(polygon: Polygon, origin: tuple[int, int], shape: tuple[int, int]) -> np.ndarray:
    """Rasterize an (x, y) polygon into a boolean mask of `shape` = (height, width).

    `origin` is the (x, y) of the mask's top-left in the polygon's coordinate
    frame, so a small window can be rasterized without allocating a full image.
    """
    from matplotlib.path import Path as MplPath

    height: int = shape[0]
    width: int = shape[1]
    if height <= 0 or width <= 0:
        return np.zeros((max(height, 0), max(width, 0)), dtype=bool)
    #*Sample at pixel centres so a polygon edge does not half-include a row
    ys, xs = np.mgrid[:height, :width]
    points: np.ndarray = np.column_stack(
        (xs.ravel() + origin[0] + 0.5, ys.ravel() + origin[1] + 0.5)
    )
    inside: np.ndarray = MplPath(np.asarray(polygon, dtype=np.float64)).contains_points(points)
    return inside.reshape(height, width)

def rasterize_polygons(
    polygons: list[Polygon | None],
    shape: tuple[int, int],
    smallest_on_top: bool = True,
) -> np.ndarray:
    """Paint stitched polygons into one uint16 label image, 0 = background.

    A pixel holds `index + 1` of the polygon it belongs to, so labels stay
    aligned with the input list even where entries are None.

    A raster holds ONE label per pixel, so overlap between neighbouring plants
    has to be resolved -- unlike the polygons themselves, which keep it. Largest
    is painted first by default, leaving smaller plants visible on top rather
    than swallowed by a big neighbour. Use the polygons, not this, for anything
    measuring area.
    """
    canvas: np.ndarray = np.zeros(shape, dtype=np.uint16)
    height: int = shape[0]
    width: int = shape[1]
    #*Bounding-box area is a cheap stand-in for polygon area and enough to order painting
    def bbox_area(item: tuple[int, Polygon]) -> float:
        points: np.ndarray = np.asarray(item[1], dtype=np.float64)
        return float(np.ptp(points[:, 0]) * np.ptp(points[:, 1]))

    indexed: list[tuple[int, Polygon]] = [
        (idx, poly) for idx, poly in enumerate(polygons) if poly is not None
    ]
    if smallest_on_top:
        indexed.sort(key=bbox_area, reverse=True)
    for idx, polygon in indexed:
        points: np.ndarray = np.asarray(polygon, dtype=np.float64)
        x0: int = max(0, int(np.floor(points[:, 0].min())))
        y0: int = max(0, int(np.floor(points[:, 1].min())))
        x1: int = min(width - 1, int(np.ceil(points[:, 0].max())))
        y1: int = min(height - 1, int(np.ceil(points[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue #*polygon lies fully outside the image
        window: tuple[int, int] = (y1 - y0 + 1, x1 - x0 + 1)
        mask: np.ndarray = polygon_to_mask(polygon, (x0, y0), window)
        canvas[y0 : y1 + 1, x0 : x1 + 1][mask] = idx + 1
    return canvas

def stitch_masks(
    crops: list[Crop],
    masks: list[np.ndarray],
    mask_index: int = 0,
    isolate_component: bool = False,
    smallest_on_top: bool = True,
) -> np.ndarray:
    """Paste the raw per-crop masks onto one full-image uint16 label image.

    The un-hulled counterpart of `stitch_predictions` -> `rasterize_polygons`:
    what the model actually predicted, holes, speckle and all. That is what
    makes it worth looking at -- a convex hull papers over exactly the fragments
    and stray blobs that explain a bad score.

    `isolate_component` defaults to False here, unlike in `stitch_predictions`,
    so nothing is cleaned up before you see it.
    """
    if len(crops) != len(masks):
        raise ValueError(f"got {len(crops)} crops but {len(masks)} masks")
    shape: tuple[int, int] = (crops[0].pot.original_height, crops[0].pot.original_width)
    canvas: np.ndarray = np.zeros(shape, dtype=np.uint16)
    prepared: list[tuple[int, Crop, np.ndarray]] = []
    for idx, (crop, mask) in enumerate(zip(crops, masks)):
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = mask[mask_index]
        mask = mask.astype(bool)
        expected: tuple[int, int] = (crop.image.height, crop.image.width)
        if mask.shape != expected:
            raise ValueError(
                f"mask {idx} has shape {mask.shape}, expected {expected} to match its crop"
            )
        if isolate_component:
            mask = largest_component_containing(mask, crop.ellipse[0], crop.ellipse[1])
        prepared.append((idx, crop, mask))
    if smallest_on_top:
        #*Big masks first, so a small plant is not buried under an over-grabbing neighbour
        prepared.sort(key=lambda item: int(item[2].sum()), reverse=True)
    for idx, crop, mask in prepared:
        left: int = crop.left
        top: int = crop.top
        window: np.ndarray = canvas[top : top + mask.shape[0], left : left + mask.shape[1]]
        window[mask] = idx + 1
    return canvas

def _label_colormap(n_labels: int, seed: int = 0, color: str | None = None):
    """Colormap over label ids, with black at 0 for the background.

    Random colours by default, so touching plants stay tellable apart. Pass
    `color` to paint every label the same instead -- better for reading the
    overall coverage, at the cost of not seeing where one plant ends and the
    next begins.
    """
    from matplotlib.colors import ListedColormap, to_rgb

    n: int = max(n_labels, 1) + 1
    if color is not None:
        colors: np.ndarray = np.tile(np.array(to_rgb(color)), (n, 1))
    else:
        rng = np.random.default_rng(seed)
        colors = rng.uniform(0.25, 1.0, size=(n, 3))
    colors[0] = 0.0 #*background
    return ListedColormap(colors)

def _overlay_labels(
    ax, labels: np.ndarray, n_labels: int, alpha: float, color: str | None = None
) -> None:
    """Draw a uint16 label image over whatever `ax` already shows, background transparent."""
    ax.imshow(
        np.ma.masked_where(labels == 0, labels), #*let the photo show through the background
        cmap=_label_colormap(n_labels, color=color),
        vmin=0,
        vmax=max(n_labels, 1),
        alpha=alpha,
        interpolation="nearest",
    )

def plot_stitched(
    file_name: str | Path,
    polygons: list[Polygon | None],
    crops: list[Crop] | None = None,
    figsize: tuple[int, int] = (16, 16),
    show_ellipses: bool = True,
    raster: bool = False,
    raster_alpha: float = 0.5,
    color: str | None = None,
) -> None:
    """Overlay every stitched polygon on the source image at once.

    Fills are semi-transparent so plants whose hulls overlap stay visible.
    Passing `crops` also draws each pot ellipse as a reference.

    `raster=True` instead paints the polygons as a filled label image, the same
    view as the stardist masks. Overlaps get resolved to a single winner there;
    see `rasterize_polygons`.

    Pots are coloured individually by default. Pass `color` (any matplotlib
    colour) to draw them all the same, which reads better as overall coverage
    but hides the boundary between two touching plants.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, Polygon as PolygonPatch
    from PIL import Image

    fig, ax = plt.subplots(figsize=figsize)
    with Image.open(file_name) as image:
        ax.imshow(image)
        image_shape: tuple[int, int] = (image.height, image.width)
    if raster:
        _overlay_labels(
            ax, rasterize_polygons(polygons, image_shape), len(polygons), raster_alpha, color
        )
    palette = plt.cm.tab20(np.linspace(0, 1, 20))
    n_empty: int = 0
    for idx, polygon in enumerate(polygons):
        if polygon is None:
            n_empty += 1
            continue
        if raster:
            continue #*already filled in by the label image, outlines would just add noise
        patch_color = color if color is not None else palette[idx % len(palette)]
        ax.add_patch(
            PolygonPatch(
                np.array(polygon), closed=True,
                facecolor=patch_color, edgecolor=patch_color, alpha=0.35, lw=2,
            )
        )
    if crops is not None and show_ellipses:
        for crop in crops:
            pot = crop.pot
            ax.add_patch(
                Ellipse(
                    (pot.x_center_abs, pot.y_center_abs),
                    2 * pot.x_radius_abs,
                    2 * pot.y_radius_abs,
                    fill=False,
                    edgecolor="r",
                    lw=1,
                )
            )
    ax.set_title(f"{len(polygons) - n_empty}/{len(polygons)} pots with a polygon")
    ax.axis("off")
    plt.tight_layout()
    plt.show()

def plot_masks(
    file_name: str | Path,
    crops: list[Crop],
    masks: list[np.ndarray],
    mask_index: int = 0,
    isolate_component: bool = False,
    alpha: float = 0.5,
    figsize: tuple[int, int] = (16, 16),
    show_ellipses: bool = True,
    color: str | None = None,
) -> None:
    """Overlay the raw per-crop masks on the source image.

    Shows the predictions as the model made them -- no convex hull. Use this to
    see WHY a pot scored badly: a mask trailing off into a neighbour reads as
    over-grabbing, a mask covering one leaf reads as a fragment. Both look like
    a tidy blob once hulled.

    One colour per pot by default; pass `color` to draw them all the same.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    from PIL import Image

    labels: np.ndarray = stitch_masks(
        crops, masks, mask_index=mask_index, isolate_component=isolate_component
    )
    fig, ax = plt.subplots(figsize=figsize)
    with Image.open(file_name) as image:
        ax.imshow(image)
    _overlay_labels(ax, labels, len(crops), alpha, color)
    if show_ellipses:
        for crop in crops:
            pot = crop.pot
            ax.add_patch(
                Ellipse(
                    (pot.x_center_abs, pot.y_center_abs),
                    2 * pot.x_radius_abs,
                    2 * pot.y_radius_abs,
                    fill=False,
                    edgecolor="r",
                    lw=1,
                )
            )
    n_empty: int = sum(1 for label in range(1, len(crops) + 1) if not (labels == label).any())
    ax.set_title(f"raw masks: {len(crops) - n_empty}/{len(crops)} pots visible")
    ax.axis("off")
    plt.tight_layout()
    plt.show()

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.spatial import ConvexHull


class PP:
    def __init__(self, collection_id: str, slot_id: str, original_width: int, original_height: int):
        self.collection_id = collection_id
        self.slot_id = slot_id
        self.original_width = original_width
        self.original_height = original_height


class Plant(PP):
    def __init__(self, figure_dict: dict, collection_id: str, slot_id: str):
        super().__init__(collection_id, slot_id, figure_dict['original_width'], figure_dict['original_height'])
        self.vertices: list[tuple] = [tuple(point_pair) for point_pair in figure_dict['value']['points']]

    # ── private helpers ──────────────────────────────────────────────────────

    def _area(self) -> float:
        """Shoelace formula."""
        pts = self.vertices
        n = len(pts)
        return abs(sum(
            pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
            for i in range(n)
        )) / 2

    def _perimeter(self) -> float:
        pts = self.vertices
        n = len(pts)
        return sum(
            math.dist(pts[i], pts[(i + 1) % n])
            for i in range(n)
        )

    def _centroid(self) -> tuple[float, float]:
        """Geometric centroid via the polygon centroid formula."""
        pts = self.vertices
        n = len(pts)
        area = self._area()
        cx = sum(
            (pts[i][0] + pts[(i + 1) % n][0]) *
            (pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1])
            for i in range(n)
        ) / (6 * area)
        cy = sum(
            (pts[i][1] + pts[(i + 1) % n][1]) *
            (pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1])
            for i in range(n)
        ) / (6 * area)
        return abs(cx), abs(cy)

    def _radii(self) -> list[float]:
        """Distances from centroid to each vertex."""
        cx, cy = self._centroid()
        return [math.dist((cx, cy), v) for v in self.vertices]

    def _bounding_box(self) -> dict:
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        return {"width": w, "height": h, "aspect_ratio": w / h if h else float("inf")}

    def _convex_hull_area(self) -> float:
        pts = np.array(self.vertices)
        try:
            hull = ConvexHull(pts)
            return hull.volume  # in 2-D, .volume is the area
        except Exception:
            return self._area()  # degenerate polygon fallback

    # ── public measurement method ────────────────────────────────────────────

    def geometric_measurements(self, plot: bool = True) -> dict:
        """
        Compute geometric measurements for this plant mask and
        optionally plot their distributions.

        Returns a dict with all scalar measurements.
        """
        area        = self._area()
        perimeter   = self._perimeter()
        centroid    = self._centroid()
        radii       = self._radii()
        bbox        = self._bounding_box()
        hull_area   = self._convex_hull_area()

        circularity = (4 * math.pi * area / perimeter ** 2) if perimeter else 0
        solidity    = (area / hull_area)                    if hull_area else 0

        measurements = {
            # size
            "area":             area,
            "perimeter":        perimeter,
            # shape
            "circularity":      circularity,        # 1 = perfect circle
            "solidity":         solidity,           # 1 = fully convex
            "vertex_count":     len(self.vertices),
            # position
            "centroid_x":       centroid[0],
            "centroid_y":       centroid[1],
            # bounding box
            "bbox_width":       bbox["width"],
            "bbox_height":      bbox["height"],
            "bbox_aspect_ratio":bbox["aspect_ratio"],
            # radii
            "radius_mean":      float(np.mean(radii)),
            "radius_std":       float(np.std(radii)),
            "radius_min":       float(np.min(radii)),
            "radius_max":       float(np.max(radii)),
            "radius_variance":  float(np.var(radii)),
        }

        if plot:
            self._plot(measurements, radii)

        return measurements

    # ── visualisation ────────────────────────────────────────────────────────

    def _plot(self, m: dict, radii: list[float]) -> None:
        GREEN  = "#4CAF50"
        DARK   = "#1b1b1b"
        MID    = "#2e2e2e"
        LIGHT  = "#e8f5e9"
        ACCENT = "#81C784"
        TEXT   = "#f0f0f0"

        fig = plt.figure(figsize=(16, 10), facecolor=DARK)
        fig.suptitle(
            f"Plant mask · {self.collection_id} / {self.slot_id}",
            color=TEXT, fontsize=14, fontweight="bold", y=0.98
        )

        gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.35,
                              left=0.06, right=0.97, top=0.91, bottom=0.07)

        axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

        def style(ax, title):
            ax.set_facecolor(MID)
            ax.set_title(title, color=TEXT, fontsize=9, pad=6)
            ax.tick_params(colors=TEXT, labelsize=7)
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")

        # ── 1. Polygon shape ─────────────────────────────────────────────────
        ax = axes[0]
        style(ax, "Polygon shape")
        pts  = self.vertices + [self.vertices[0]]          # close the ring
        xs   = [p[0] for p in pts]
        ys   = [p[1] for p in pts]
        cx, cy = m["centroid_x"], m["centroid_y"]

        ax.fill(xs[:-1], ys[:-1], color=GREEN, alpha=0.25)
        ax.plot(xs, ys, color=GREEN, lw=1.5)
        ax.scatter([v[0] for v in self.vertices], [v[1] for v in self.vertices],
                   color=ACCENT, s=18, zorder=3)
        ax.plot(cx, cy, marker="+", color="white", ms=10, mew=2, zorder=4)

        # centroid spokes
        for v in self.vertices:
            ax.plot([cx, v[0]], [cy, v[1]], color="white", lw=0.4, alpha=0.35)

        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xlabel("x (px)", color=TEXT, fontsize=7)
        ax.set_ylabel("y (px)", color=TEXT, fontsize=7)

        # ── 2. Radii distribution ────────────────────────────────────────────
        ax = axes[1]
        style(ax, "Radii distribution")
        ax.hist(radii, bins=max(5, len(radii) // 3),
                color=GREEN, edgecolor=DARK, alpha=0.85)
        for val, lbl, col in [
            (m["radius_mean"], "mean", "white"),
            (m["radius_min"],  "min",  ACCENT),
            (m["radius_max"],  "max",  "#EF9A9A"),
        ]:
            ax.axvline(val, color=col, lw=1.4, linestyle="--", label=lbl)
        ax.legend(fontsize=7, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
        ax.set_xlabel("radius (px)", color=TEXT, fontsize=7)
        ax.set_ylabel("count",       color=TEXT, fontsize=7)

        # ── 3. Radii by vertex index (polar-like line) ───────────────────────
        ax = axes[2]
        style(ax, "Radii by vertex")
        idx = range(len(radii))
        ax.fill_between(idx, radii, color=GREEN, alpha=0.3)
        ax.plot(idx, radii, color=GREEN, lw=1.5)
        ax.axhline(m["radius_mean"], color="white", lw=1, linestyle="--", label="mean")
        ax.legend(fontsize=7, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
        ax.set_xlabel("vertex index", color=TEXT, fontsize=7)
        ax.set_ylabel("radius (px)",  color=TEXT, fontsize=7)

        # ── 4. Bounding box with polygon overlay ─────────────────────────────
        ax = axes[3]
        style(ax, "Bounding box")
        verts = self.vertices
        min_x = min(v[0] for v in verts)
        min_y = min(v[1] for v in verts)
        ax.fill([v[0] for v in verts], [v[1] for v in verts], color=GREEN, alpha=0.3)
        ax.plot([v[0] for v in verts] + [verts[0][0]],
                [v[1] for v in verts] + [verts[0][1]], color=GREEN, lw=1.2)
        rect = mpatches.Rectangle(
            (min_x, min_y), m["bbox_width"], m["bbox_height"],
            linewidth=1.5, edgecolor=ACCENT, facecolor="none", linestyle="--"
        )
        ax.add_patch(rect)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xlabel("x (px)", color=TEXT, fontsize=7)
        ax.set_ylabel("y (px)", color=TEXT, fontsize=7)
        ratio_lbl = mpatches.Patch(color="none",
                                   label=f"aspect ratio {m['bbox_aspect_ratio']:.2f}")
        ax.legend(handles=[ratio_lbl], fontsize=7, labelcolor=TEXT,
                  facecolor=MID, edgecolor="#444")

        # ── 5. Shape quality gauges (circularity & solidity) ─────────────────
        ax = axes[4]
        style(ax, "Shape quality")
        names  = ["Circularity", "Solidity"]
        values = [m["circularity"], m["solidity"]]
        bars   = ax.barh(names, values, color=[GREEN, ACCENT],
                         edgecolor=DARK, height=0.45)
        ax.set_xlim(0, 1)
        ax.axvline(1, color="#555", lw=0.8, linestyle=":")
        for bar, val in zip(bars, values):
            ax.text(min(val + 0.03, 0.95), bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", color=TEXT, fontsize=8)
        ax.set_xlabel("score (0 → 1)", color=TEXT, fontsize=7)

        # ── 6. Key scalar summary ────────────────────────────────────────────
        ax = axes[5]
        ax.set_facecolor(MID)
        ax.axis("off")
        ax.set_title("Key measurements", color=TEXT, fontsize=9, pad=6)

        rows = [
            ("Area",            f"{m['area']:.1f} px²"),
            ("Perimeter",       f"{m['perimeter']:.1f} px"),
            ("Circularity",     f"{m['circularity']:.4f}"),
            ("Solidity",        f"{m['solidity']:.4f}"),
            ("Vertices",        f"{m['vertex_count']}"),
            ("Centroid",        f"({m['centroid_x']:.1f}, {m['centroid_y']:.1f})"),
            ("BBox W × H",      f"{m['bbox_width']:.1f} × {m['bbox_height']:.1f} px"),
            ("Radius mean±std", f"{m['radius_mean']:.1f} ± {m['radius_std']:.1f}"),
            ("Radius min/max",  f"{m['radius_min']:.1f} / {m['radius_max']:.1f}"),
        ]

        for i, (label, value) in enumerate(rows):
            y_pos = 0.93 - i * 0.105
            ax.text(0.02, y_pos, label, transform=ax.transAxes,
                    color=ACCENT, fontsize=8, va="top")
            ax.text(0.55, y_pos, value, transform=ax.transAxes,
                    color=TEXT, fontsize=8, va="top")
            if i < len(rows) - 1:
                ax.axhline(y_pos - 0.05, color="#444", lw=0.5, xmin=0.01, xmax=0.99)

        plt.savefig("plant_geometry_report.png", dpi=140, bbox_inches="tight",
                    facecolor=DARK)
        plt.show()


# ── population-level analysis ────────────────────────────────────────────────

from scipy import stats as _stats

# Scalar attributes whose distributions we want to analyse across all plants.
_DIST_ATTRS = [
    "area", "perimeter", "circularity", "solidity",
    "bbox_aspect_ratio", "radius_mean", "radius_std", "vertex_count",
]

def analyse_plants(plants: list[Plant], plot: bool = True) -> dict:
    """
    Aggregate geometric measurements across a list of Plant instances.

    For every scalar attribute returns:
        min, max, mean, median, std, variance, skewness, kurtosis

    Also computes:
        - nearest-neighbour distances between centroids (spatial spread)
        - outlier flags per attribute (|z-score| > 2)
        - shape archetype counts (convex/concave × round/elongated)

    Parameters
    ----------
    plants : list[Plant]
        Collection of Plant objects to analyse.
    plot : bool
        If True, renders the full population dashboard.

    Returns
    -------
    dict with keys:
        "per_plant"   – list of raw measurement dicts (one per plant)
        "stats"       – {attr: {min, max, mean, …}} for each _DIST_ATTR
        "nn_distances"– nearest-neighbour centroid distances array
        "outliers"    – {attr: [indices of outlier plants]}
        "archetypes"  – counts for the 4 shape quadrants
    """
    # ── 1. Collect raw measurements ──────────────────────────────────────────
    per_plant = [p.geometric_measurements(plot=False) for p in plants]

    # ── 2. Per-attribute descriptive statistics ──────────────────────────────
    population_stats = {}
    for attr in _DIST_ATTRS:
        vals = np.array([m[attr] for m in per_plant], dtype=float)
        population_stats[attr] = {
            "min":      float(vals.min()),
            "max":      float(vals.max()),
            "mean":     float(vals.mean()),
            "median":   float(np.median(vals)),
            "std":      float(vals.std()),
            "variance": float(vals.var()),
            "skewness": float(_stats.skew(vals)),
            "kurtosis": float(_stats.kurtosis(vals)),  # excess kurtosis
        }

    # ── 3. Nearest-neighbour centroid distances ──────────────────────────────
    centroids = np.array([[m["centroid_x"], m["centroid_y"]] for m in per_plant])
    nn_distances = _nearest_neighbour_distances(centroids)

    # ── 4. Outlier flagging (|z| > 2) ───────────────────────────────────────
    outliers = {}
    for attr in _DIST_ATTRS:
        vals = np.array([m[attr] for m in per_plant], dtype=float)
        z    = np.abs(_stats.zscore(vals))
        outliers[attr] = [i for i, zi in enumerate(z) if zi > 2]

    # ── 5. Shape archetypes ──────────────────────────────────────────────────
    circ_thresh     = np.median([m["circularity"] for m in per_plant])
    solidity_thresh = np.median([m["solidity"]    for m in per_plant])
    archetypes = {"round_convex": 0, "round_concave": 0,
                  "elongated_convex": 0, "elongated_concave": 0}
    for m in per_plant:
        round_    = m["circularity"] >= circ_thresh
        convex_   = m["solidity"]    >= solidity_thresh
        key = ("round" if round_ else "elongated") + "_" + ("convex" if convex_ else "concave")
        archetypes[key] += 1

    # ── 6. Overlap grid ─────────────────────────────────────────────────────
    grids = overlap_heatmap(plants, plot=False)

    result = {
        "per_plant":    per_plant,
        "stats":        population_stats,
        "nn_distances": nn_distances,
        "outliers":     outliers,
        "archetypes":   archetypes,
        "overlap_grid_location": grids["location"],
        "overlap_grid_aligned":  grids["aligned"],
    }

    if plot:
        _plot_population(per_plant, population_stats, centroids,
                         nn_distances, outliers, archetypes)
        _plot_overlap_heatmap(grids["location"], grids["aligned"])

    return result


def overlap_heatmap(plants: list,
                    canvas_w: int = None,
                    canvas_h: int = None,
                    plot: bool = True) -> "dict":
    """
    Rasterise every plant polygon onto a shared pixel grid in two modes and
    count how many polygons cover each pixel.

    Parameters
    ----------
    plants   : list of Plant instances (all should share the same image space)
    canvas_w : width of the raster canvas; defaults to max original_width
    canvas_h : height of the raster canvas; defaults to max original_height
    plot     : if True, renders both heatmaps side-by-side in one figure

    Returns
    -------
    dict with keys:
        "location" : np.ndarray (H, W) — overlap counts in image space
        "aligned"  : np.ndarray (H, W) — overlap counts with centroids aligned
    """
    W = canvas_w or max(p.original_width  for p in plants)
    H = canvas_h or max(p.original_height for p in plants)

    grid_loc = _build_overlap_grid(plants, W, H, mode="location")
    grid_aln = _build_overlap_grid(plants, W, H, mode="aligned")

    if plot:
        _plot_overlap_heatmap(grid_loc, grid_aln)

    return {"location": grid_loc, "aligned": grid_aln}


def _build_overlap_grid(plants: list, W: int, H: int,
                        mode: str = "location") -> "np.ndarray":
    """
    Rasterise each polygon and accumulate per-pixel overlap counts.

    Parameters
    ----------
    mode : "location"
        Use vertices as-is in image space.  Reveals true spatial occlusion.
    mode : "aligned"
        Translate each polygon so its centroid sits at the canvas centre
        before rasterising.  Reveals shared morphology regardless of position.
    """
    from matplotlib.path import Path as MplPath

    # pixel centre coordinates — built once, reused for every polygon
    ys, xs   = np.mgrid[0:H, 0:W]
    pts_flat = np.column_stack([xs.ravel(), ys.ravel()])   # (H*W, 2)

    anchor = np.array([W / 2.0, H / 2.0])                 # common centre
    grid   = np.zeros((H, W), dtype=np.int32)

    for plant in plants:
        verts = np.array(plant.vertices, dtype=float)
        if len(verts) < 3:
            continue

        if mode == "aligned":
            cx = float(np.mean(verts[:, 0]))
            cy = float(np.mean(verts[:, 1]))
            verts = verts - np.array([cx, cy]) + anchor   # translate to anchor

        path   = MplPath(list(map(tuple, verts)) + [tuple(verts[0])])
        inside = path.contains_points(pts_flat)
        grid  += inside.reshape(H, W).astype(np.int32)

    return grid


def _plot_overlap_heatmap(grid_loc: "np.ndarray", grid_aln: "np.ndarray") -> None:
    """Render location-based and centroid-aligned overlap heatmaps side by side."""
    import matplotlib.cm as cm
    DARK = "#1b1b1b"; TEXT = "#f0f0f0"; MID = "#2e2e2e"

    fig = plt.figure(figsize=(20, 10), facecolor=DARK)
    fig.suptitle("Polygon overlap heatmaps", color=TEXT,
                 fontsize=13, fontweight="bold", y=0.99)

    # two columns, each split into heatmap (wide) + histogram (narrow)
    gs = fig.add_gridspec(1, 4, wspace=0.12,
                          left=0.04, right=0.97, top=0.91, bottom=0.08,
                          width_ratios=[3, 1.2, 3, 1.2])

    def _draw_pair(ax_map, ax_hist, grid, title):
        max_ov   = int(grid.max())
        covered  = int((grid > 0).sum())
        total_px = grid.size

        ax_map.set_facecolor(DARK)
        im = ax_map.imshow(grid, origin="upper", cmap="plasma",
                           vmin=0, vmax=max(max_ov, 1),
                           aspect="equal", interpolation="nearest")
        cbar = fig.colorbar(im, ax=ax_map, pad=0.015, fraction=0.035)
        cbar.set_label("# polygons", color=TEXT, fontsize=7)
        cbar.ax.tick_params(colors=TEXT, labelsize=6)
        cbar.ax.yaxis.set_major_locator(
            plt.MaxNLocator(integer=True, nbins=min(max_ov, 8))
        )
        ax_map.set_title(
            f"{title}\nmax overlap = {max_ov}  ·  covered = {covered/total_px*100:.1f}%",
            color=TEXT, fontsize=8, pad=5
        )
        ax_map.tick_params(colors=TEXT, labelsize=7)
        for sp in ax_map.spines.values():
            sp.set_edgecolor("#444")
        ax_map.set_xlabel("x (px)", color=TEXT, fontsize=7)
        ax_map.set_ylabel("y (px)", color=TEXT, fontsize=7)

        # histogram
        ax_hist.set_facecolor(MID)
        ax_hist.set_title("Distribution", color=TEXT, fontsize=8, pad=5)
        ax_hist.tick_params(colors=TEXT, labelsize=7)
        for sp in ax_hist.spines.values():
            sp.set_edgecolor("#444")

        counts = np.bincount(grid.ravel(), minlength=max_ov + 1)
        levels = np.arange(1, max_ov + 1)
        if len(levels):
            norm   = plt.Normalize(vmin=1, vmax=max(max_ov, 1))
            colors = cm.plasma(norm(levels))
            bars   = ax_hist.barh(levels, counts[1:], color=colors,
                                  edgecolor=DARK, height=0.7)
            for bar, cnt in zip(bars, counts[1:]):
                if cnt > 0:
                    ax_hist.text(
                        bar.get_width() + total_px * 0.003,
                        bar.get_y() + bar.get_height() / 2,
                        f"{cnt:,}", va="center", color=TEXT, fontsize=6
                    )
            ax_hist.set_yticks(levels)
            ax_hist.set_yticklabels(
                [f"{l} plant{'s' if l>1 else ''}" for l in levels],
                color=TEXT, fontsize=6
            )
            ax_hist.set_xlabel("pixel count", color=TEXT, fontsize=7)
            ax_hist.set_xlim(right=counts[1:].max() * 1.3)

    _draw_pair(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]),
               grid_loc, "Location-based  (image space)")
    _draw_pair(fig.add_subplot(gs[2]), fig.add_subplot(gs[3]),
               grid_aln, "Centroid-aligned  (shape morphology)")

    plt.savefig("plant_overlap_heatmap.png", dpi=140, bbox_inches="tight",
                facecolor=DARK)
    plt.show()


def _nearest_neighbour_distances(centroids: np.ndarray) -> np.ndarray:
    """For each centroid, distance to its closest neighbour."""
    if len(centroids) < 2:
        return np.array([0.0])
    dists = []
    for i, c in enumerate(centroids):
        others = np.delete(centroids, i, axis=0)
        dists.append(float(np.min(np.linalg.norm(others - c, axis=1))))
    return np.array(dists)


def _plot_population(per_plant, pop_stats, centroids,
                     nn_distances, outliers, archetypes) -> None:
    GREEN  = "#4CAF50"; DARK = "#1b1b1b"; MID = "#2e2e2e"
    ACCENT = "#81C784"; RED  = "#EF9A9A"; TEXT = "#f0f0f0"
    ORANGE = "#FFB74D"

    fig = plt.figure(figsize=(20, 14), facecolor=DARK)
    fig.suptitle(f"Population analysis  ·  {len(per_plant)} plants",
                 color=TEXT, fontsize=15, fontweight="bold", y=0.99)

    gs = fig.add_gridspec(3, 4, hspace=0.52, wspace=0.38,
                          left=0.05, right=0.97, top=0.94, bottom=0.05)

    def style(ax, title):
        ax.set_facecolor(MID)
        ax.set_title(title, color=TEXT, fontsize=9, pad=6)
        ax.tick_params(colors=TEXT, labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#444")

    def hist_with_stats(ax, attr, label, color=GREEN):
        """Histogram + mean/median lines + skew annotation."""
        vals = np.array([m[attr] for m in per_plant], dtype=float)
        s    = pop_stats[attr]
        ax.hist(vals, bins="auto", color=color, edgecolor=DARK, alpha=0.85)
        ax.axvline(s["mean"],   color="white",  lw=1.3, ls="--", label="mean")
        ax.axvline(s["median"], color=ORANGE,   lw=1.3, ls=":",  label="median")
        # mark outliers
        out_vals = vals[[i for i in outliers[attr] if i < len(vals)]]
        if len(out_vals):
            ax.scatter(out_vals, np.zeros_like(out_vals) + ax.get_ylim()[1] * 0.05,
                       color=RED, s=30, zorder=4, marker="x", label="outlier")
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
        ax.set_xlabel(label, color=TEXT, fontsize=7)
        ax.set_ylabel("count", color=TEXT, fontsize=7)
        ax.text(0.97, 0.95, f"skew={s['skewness']:.2f}\nkurt={s['kurtosis']:.2f}",
                transform=ax.transAxes, color=ACCENT, fontsize=6.5,
                va="top", ha="right")

    # ── Row 0: core shape distributions ─────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0]); style(ax, "Area distribution")
    hist_with_stats(ax, "area", "area (px²)")

    ax = fig.add_subplot(gs[0, 1]); style(ax, "Perimeter distribution")
    hist_with_stats(ax, "perimeter", "perimeter (px)", ACCENT)

    ax = fig.add_subplot(gs[0, 2]); style(ax, "Circularity distribution")
    hist_with_stats(ax, "circularity", "circularity", GREEN)

    ax = fig.add_subplot(gs[0, 3]); style(ax, "Solidity distribution")
    hist_with_stats(ax, "solidity", "solidity", ACCENT)

    # ── Row 1: spatial & radius ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0]); style(ax, "Centroid spatial map")
    # colour-code by area
    areas = np.array([m["area"] for m in per_plant], dtype=float)
    sc = ax.scatter(centroids[:, 0], centroids[:, 1],
                    c=areas, cmap="Greens", s=40, edgecolors=ACCENT, lw=0.5, zorder=3)
    # flag spatial outliers
    out_idx = outliers.get("area", [])
    if out_idx:
        ax.scatter(centroids[out_idx, 0], centroids[out_idx, 1],
                   color=RED, s=60, marker="x", zorder=4, label="area outlier")
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.ax.tick_params(colors=TEXT, labelsize=6)
    cbar.set_label("area (px²)", color=TEXT, fontsize=6)
    ax.set_xlabel("centroid x", color=TEXT, fontsize=7)
    ax.set_ylabel("centroid y", color=TEXT, fontsize=7)
    ax.invert_yaxis()

    ax = fig.add_subplot(gs[1, 1]); style(ax, "Nearest-neighbour distances")
    ax.hist(nn_distances, bins="auto", color=ORANGE, edgecolor=DARK, alpha=0.85)
    ax.axvline(nn_distances.mean(), color="white", lw=1.3, ls="--", label="mean")
    ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.set_xlabel("distance (px)", color=TEXT, fontsize=7)
    ax.set_ylabel("count",         color=TEXT, fontsize=7)

    ax = fig.add_subplot(gs[1, 2]); style(ax, "Radius mean distribution")
    hist_with_stats(ax, "radius_mean", "radius mean (px)")

    ax = fig.add_subplot(gs[1, 3]); style(ax, "BBox aspect ratio")
    hist_with_stats(ax, "bbox_aspect_ratio", "width / height", ORANGE)

    # ── Row 2: correlations & archetypes ────────────────────────────────────
    ax = fig.add_subplot(gs[2, 0]); style(ax, "Area vs. Circularity")
    circ_vals = np.array([m["circularity"] for m in per_plant])
    out_set   = set(outliers.get("area", []) + outliers.get("circularity", []))
    normal_idx = [i for i in range(len(per_plant)) if i not in out_set]
    out_list   = list(out_set)
    if normal_idx:
        ax.scatter(areas[normal_idx], circ_vals[normal_idx],
                   color=GREEN, s=22, alpha=0.7, edgecolors="none")
    if out_list:
        ax.scatter(areas[out_list], circ_vals[out_list],
                   color=RED, s=30, marker="x", label="outlier", zorder=4)
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.set_xlabel("area (px²)",    color=TEXT, fontsize=7)
    ax.set_ylabel("circularity",   color=TEXT, fontsize=7)

    ax = fig.add_subplot(gs[2, 1]); style(ax, "Area vs. Solidity")
    solid_vals = np.array([m["solidity"] for m in per_plant])
    out_set2   = set(outliers.get("area", []) + outliers.get("solidity", []))
    normal2    = [i for i in range(len(per_plant)) if i not in out_set2]
    out2       = list(out_set2)
    if normal2:
        ax.scatter(areas[normal2], solid_vals[normal2],
                   color=ACCENT, s=22, alpha=0.7, edgecolors="none")
    if out2:
        ax.scatter(areas[out2], solid_vals[out2],
                   color=RED, s=30, marker="x", label="outlier", zorder=4)
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.set_xlabel("area (px²)", color=TEXT, fontsize=7)
    ax.set_ylabel("solidity",   color=TEXT, fontsize=7)

    ax = fig.add_subplot(gs[2, 2]); style(ax, "Correlation matrix")
    corr_attrs = ["area", "perimeter", "circularity", "solidity",
                  "radius_mean", "bbox_aspect_ratio"]
    mat = np.array([[m[a] for a in corr_attrs] for m in per_plant], dtype=float)
    corr = np.corrcoef(mat.T)
    im = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ticks = range(len(corr_attrs))
    short = ["area", "perim", "circ", "solid", "r_mean", "ar"]
    ax.set_xticks(ticks); ax.set_xticklabels(short, rotation=35,
                                              ha="right", color=TEXT, fontsize=6)
    ax.set_yticks(ticks); ax.set_yticklabels(short, color=TEXT, fontsize=6)
    for i in range(len(corr_attrs)):
        for j in range(len(corr_attrs)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    fontsize=5.5, color="black" if abs(corr[i,j]) > 0.4 else TEXT)
    cbar2 = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cbar2.ax.tick_params(colors=TEXT, labelsize=5)

    ax = fig.add_subplot(gs[2, 3]); style(ax, "Shape archetypes")
    labels = [k.replace("_", "\n") for k in archetypes]
    values = list(archetypes.values())
    colors = [GREEN, ACCENT, ORANGE, RED]
    bars   = ax.bar(labels, values, color=colors, edgecolor=DARK, width=0.6)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha="center", color=TEXT, fontsize=8)
    ax.set_ylabel("count", color=TEXT, fontsize=7)

    plt.savefig("plant_population_report.png", dpi=140, bbox_inches="tight",
                facecolor=DARK)
    plt.show()

# ════════════════════════════════════════════════════════════════════════════
# Pot  (ellipse)
# ════════════════════════════════════════════════════════════════════════════

class Pot(PP):
    def __init__(self, figure_dict: dict, collection_id: str, slot_id: str):
        super().__init__(collection_id, slot_id,
                         figure_dict['original_width'],
                         figure_dict['original_height'])
        value: dict = figure_dict['value']
        self.x_center       = value['x']
        self.x_center_rltv  = value['x'] / figure_dict['original_width']
        self.y_center       = value['y']
        self.y_center_rltv  = value['y'] / figure_dict['original_height']
        self.x_radius       = value['radiusX']
        self.y_radius       = value['radiusY']

    # ── private helpers ──────────────────────────────────────────────────────

    def _area(self) -> float:
        """π · rx · ry"""
        return math.pi * self.x_radius * self.y_radius

    def _perimeter(self) -> float:
        """Ramanujan's second approximation — accurate to <0.02% for all eccentricities."""
        a, b = max(self.x_radius, self.y_radius), min(self.x_radius, self.y_radius)
        h = ((a - b) / (a + b)) ** 2
        return math.pi * (a + b) * (1 + (3*h) / (10 + math.sqrt(4 - 3*h)))

    def _eccentricity(self) -> float:
        """0 = circle, →1 = increasingly flat."""
        a, b = max(self.x_radius, self.y_radius), min(self.x_radius, self.y_radius)
        return math.sqrt(1 - (b / a) ** 2)

    def _aspect_ratio(self) -> float:
        """rx / ry.  >1 = wider than tall, <1 = taller than wide."""
        return self.x_radius / self.y_radius if self.y_radius else float('inf')

    def _orientation(self) -> str:
        if self.x_radius > self.y_radius * 1.05:
            return "horizontal"
        if self.y_radius > self.x_radius * 1.05:
            return "vertical"
        return "circular"

    def _relative_area(self) -> float:
        """Fraction of the image frame occupied by the pot."""
        return self._area() / (self.original_width * self.original_height)

    # ── public measurement method ────────────────────────────────────────────

    def geometric_measurements(self, plot: bool = True) -> dict:
        """
        Compute geometric measurements for this Pot ellipse and
        optionally render a single-instance visual report.

        Returns a flat dict of all scalar measurements.
        """
        m = {
            # size
            "area":           self._area(),
            "perimeter":      self._perimeter(),
            "relative_area":  self._relative_area(),
            # radii
            "x_radius":       self.x_radius,
            "y_radius":       self.y_radius,
            "radius_major":   max(self.x_radius, self.y_radius),
            "radius_minor":   min(self.x_radius, self.y_radius),
            # shape
            "eccentricity":   self._eccentricity(),
            "aspect_ratio":   self._aspect_ratio(),
            "orientation":    self._orientation(),
            # position (absolute)
            "x_center":       self.x_center,
            "y_center":       self.y_center,
            # position (relative)
            "x_center_rltv":  self.x_center_rltv,
            "y_center_rltv":  self.y_center_rltv,
        }
        if plot:
            self._plot(m)
        return m

    # ── visualisation ────────────────────────────────────────────────────────

    def _plot(self, m: dict) -> None:
        GREEN  = "#4CAF50"; DARK = "#1b1b1b"; MID = "#2e2e2e"
        ACCENT = "#81C784"; TEXT = "#f0f0f0"; ORANGE = "#FFB74D"

        fig = plt.figure(figsize=(14, 8), facecolor=DARK)
        fig.suptitle(
            f"Pot  ·  {self.collection_id} / {self.slot_id}",
            color=TEXT, fontsize=13, fontweight="bold", y=0.99
        )

        gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.38,
                              left=0.07, right=0.97, top=0.91, bottom=0.07)
        axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

        def style(ax, title):
            ax.set_facecolor(MID); ax.set_title(title, color=TEXT, fontsize=9, pad=6)
            ax.tick_params(colors=TEXT, labelsize=7)
            for sp in ax.spines.values(): sp.set_edgecolor("#444")

        # ── 1. Ellipse in image frame ────────────────────────────────────────
        ax = axes[0]; style(ax, "Ellipse in image frame")
        img_rect = mpatches.FancyBboxPatch(
            (0, 0), self.original_width, self.original_height,
            boxstyle="square,pad=0", linewidth=1,
            edgecolor="#555", facecolor="#111"
        )
        ax.add_patch(img_rect)
        ellipse = mpatches.Ellipse(
            (self.x_center, self.y_center),
            width=2 * self.x_radius, height=2 * self.y_radius,
            edgecolor=GREEN, facecolor=GREEN, alpha=0.35, linewidth=1.5
        )
        ax.add_patch(ellipse)
        # axes lines
        ax.annotate("", xy=(self.x_center + self.x_radius, self.y_center),
                    xytext=(self.x_center - self.x_radius, self.y_center),
                    arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=1.2))
        ax.annotate("", xy=(self.x_center, self.y_center + self.y_radius),
                    xytext=(self.x_center, self.y_center - self.y_radius),
                    arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.2))
        ax.plot(self.x_center, self.y_center, "+", color="white", ms=9, mew=1.8)
        ax.set_xlim(0, self.original_width); ax.set_ylim(0, self.original_height)
        ax.invert_yaxis(); ax.set_aspect("equal")
        ax.set_xlabel("x (px)", color=TEXT, fontsize=7)
        ax.set_ylabel("y (px)", color=TEXT, fontsize=7)
        # legend
        rx_patch = mpatches.Patch(color=ACCENT, label=f"rx = {self.x_radius:.1f} px")
        ry_patch = mpatches.Patch(color=ORANGE, label=f"ry = {self.y_radius:.1f} px")
        ax.legend(handles=[rx_patch, ry_patch], fontsize=7,
                  labelcolor=TEXT, facecolor=MID, edgecolor="#444")

        # ── 2. Radii bar ─────────────────────────────────────────────────────
        ax = axes[1]; style(ax, "Radii comparison")
        bars = ax.bar(["rx (x-radius)", "ry (y-radius)"],
                      [self.x_radius, self.y_radius],
                      color=[ACCENT, ORANGE], edgecolor=DARK, width=0.5)
        for bar, val in zip(bars, [self.x_radius, self.y_radius]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{val:.1f}", ha="center", color=TEXT, fontsize=8)
        ax.set_ylabel("pixels", color=TEXT, fontsize=7)

        # ── 3. Shape quality gauges ──────────────────────────────────────────
        ax = axes[2]; style(ax, "Shape descriptors")
        names  = ["Eccentricity", "Relative area\n(×100)"]
        values = [m["eccentricity"], m["relative_area"] * 100]
        colors = [GREEN, ACCENT]
        bars   = ax.barh(names, values, color=colors, edgecolor=DARK, height=0.45)
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f"{val:.4f}", va="center", color=TEXT, fontsize=8)
        ax.set_xlim(0, max(values) * 1.35)
        ax.set_xlabel("value", color=TEXT, fontsize=7)

        # ── 4. Relative position in frame ────────────────────────────────────
        ax = axes[3]; style(ax, "Relative position in frame")
        frame = mpatches.FancyBboxPatch(
            (0, 0), 1, 1, boxstyle="square,pad=0",
            linewidth=1, edgecolor="#555", facecolor="#111"
        )
        ax.add_patch(frame)
        # scale radii to relative space for display
        rx_r = self.x_radius / self.original_width
        ry_r = self.y_radius / self.original_height
        ellipse_r = mpatches.Ellipse(
            (m["x_center_rltv"], m["y_center_rltv"]),
            width=2*rx_r, height=2*ry_r,
            edgecolor=GREEN, facecolor=GREEN, alpha=0.35, linewidth=1.5
        )
        ax.add_patch(ellipse_r)
        ax.plot(m["x_center_rltv"], m["y_center_rltv"],
                "+", color="white", ms=9, mew=1.8)
        # crosshair guidelines
        ax.axhline(m["y_center_rltv"], color="#555", lw=0.6, ls="--")
        ax.axvline(m["x_center_rltv"], color="#555", lw=0.6, ls="--")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.invert_yaxis(); ax.set_aspect("equal")
        ax.set_xlabel("x  (relative)", color=TEXT, fontsize=7)
        ax.set_ylabel("y  (relative)", color=TEXT, fontsize=7)
        ax.text(m["x_center_rltv"] + 0.03, m["y_center_rltv"] - 0.05,
                f"({m['x_center_rltv']:.2f}, {m['y_center_rltv']:.2f})",
                color=TEXT, fontsize=6.5)

        # ── 5. Orientation badge ─────────────────────────────────────────────
        ax = axes[4]; style(ax, "Orientation")
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_aspect("equal")
        a_norm = max(self.x_radius, self.y_radius)
        rx_n   = self.x_radius / a_norm
        ry_n   = self.y_radius / a_norm
        ellipse_norm = mpatches.Ellipse(
            (0, 0), width=2*rx_n, height=2*ry_n,
            edgecolor=GREEN, facecolor=GREEN, alpha=0.4, linewidth=2
        )
        ax.add_patch(ellipse_norm)
        orientation_color = {"horizontal": ACCENT, "vertical": ORANGE,
                             "circular": "white"}[m["orientation"]]
        ax.set_title(
            f"Orientation  ·  {m['orientation']}\naspect ratio = {m['aspect_ratio']:.3f}",
            color=orientation_color, fontsize=8, pad=6
        )
        ax.axis("off")

        # ── 6. Key scalar summary ────────────────────────────────────────────
        ax = axes[5]; ax.set_facecolor(MID); ax.axis("off")
        ax.set_title("Key measurements", color=TEXT, fontsize=9, pad=6)
        rows = [
            ("Area",          f"{m['area']:.1f} px²"),
            ("Perimeter",     f"{m['perimeter']:.1f} px"),
            ("Relative area", f"{m['relative_area']*100:.3f}%"),
            ("rx / ry",       f"{m['x_radius']:.1f} / {m['y_radius']:.1f} px"),
            ("Eccentricity",  f"{m['eccentricity']:.4f}"),
            ("Aspect ratio",  f"{m['aspect_ratio']:.4f}"),
            ("Orientation",   m['orientation']),
            ("Center (abs)",  f"({m['x_center']:.1f}, {m['y_center']:.1f})"),
            ("Center (rel)",  f"({m['x_center_rltv']:.3f}, {m['y_center_rltv']:.3f})"),
        ]
        for i, (label, value) in enumerate(rows):
            y_pos = 0.93 - i * 0.105
            ax.text(0.02, y_pos, label, transform=ax.transAxes,
                    color=ACCENT, fontsize=8, va="top")
            ax.text(0.55, y_pos, value, transform=ax.transAxes,
                    color=TEXT, fontsize=8, va="top")
            if i < len(rows) - 1:
                ax.axhline(y_pos - 0.05, color="#444", lw=0.5, xmin=0.01, xmax=0.99)

        plt.savefig("pot_geometry_report.png", dpi=140, bbox_inches="tight",
                    facecolor=DARK)
        plt.show()


# ── Pot population analysis ──────────────────────────────────────────────────

from scipy import stats as _stats_pot   # already imported as _stats above for plants

_POT_DIST_ATTRS = [
    "area", "perimeter", "relative_area",
    "x_radius", "y_radius", "radius_major", "radius_minor",
    "eccentricity", "aspect_ratio",
    "x_center_rltv", "y_center_rltv",
]


def analyse_pots(pots: list, plot: bool = True) -> dict:
    """
    Aggregate geometric measurements across a list of Pot instances.

    For every scalar attribute returns:
        min, max, mean, median, std, variance, skewness, kurtosis

    Also computes:
        - orientation counts  (horizontal / vertical / circular)
        - outlier flags per attribute (|z-score| > 2)
        - nearest-neighbour distances between pot centres

    Parameters
    ----------
    pots : list[Pot]
    plot : bool  — render the population dashboard if True

    Returns
    -------
    dict with keys:
        "per_pot"        – list of raw measurement dicts
        "stats"          – {attr: {min, max, mean, …}}
        "orientations"   – {"horizontal": N, "vertical": N, "circular": N}
        "outliers"       – {attr: [indices]}
        "nn_distances"   – nearest-neighbour centre distances
    """
    per_pot = [p.geometric_measurements(plot=False) for p in pots]

    # ── descriptive stats ────────────────────────────────────────────────────
    population_stats = {}
    for attr in _POT_DIST_ATTRS:
        vals = np.array([m[attr] for m in per_pot], dtype=float)
        population_stats[attr] = {
            "min":      float(vals.min()),
            "max":      float(vals.max()),
            "mean":     float(vals.mean()),
            "median":   float(np.median(vals)),
            "std":      float(vals.std()),
            "variance": float(vals.var()),
            "skewness": float(_stats_pot.skew(vals)),
            "kurtosis": float(_stats_pot.kurtosis(vals)),
        }

    # ── orientation counts ────────────────────────────────────────────────────
    orientations = {"horizontal": 0, "vertical": 0, "circular": 0}
    for m in per_pot:
        orientations[m["orientation"]] += 1

    # ── outliers (|z| > 2) ────────────────────────────────────────────────────
    outliers = {}
    for attr in _POT_DIST_ATTRS:
        vals = np.array([m[attr] for m in per_pot], dtype=float)
        z    = np.abs(_stats_pot.zscore(vals))
        outliers[attr] = [i for i, zi in enumerate(z) if zi > 2]

    # ── nearest-neighbour distances ───────────────────────────────────────────
    centres      = np.array([[m["x_center"], m["y_center"]] for m in per_pot])
    nn_distances = _nearest_neighbour_distances(centres)   # reuse plant helper

    # ── overlap grids ────────────────────────────────────────────────────────
    grids = overlap_heatmap_pots(pots, plot=False)

    result = {
        "per_pot":               per_pot,
        "stats":                 population_stats,
        "orientations":          orientations,
        "outliers":              outliers,
        "nn_distances":          nn_distances,
        "overlap_grid_location": grids["location"],
        "overlap_grid_aligned":  grids["aligned"],
    }

    if plot:
        _plot_pot_population(per_pot, population_stats, outliers,
                             orientations, nn_distances)
        _plot_overlap_heatmap_pots(grids["location"], grids["aligned"])

    return result


def overlap_heatmap_pots(pots: list,
                         canvas_w: int = None,
                         canvas_h: int = None,
                         plot: bool = True) -> dict:
    """
    Rasterise every Pot ellipse onto a shared pixel grid in two modes.

    Uses the exact ellipse equation  ((x-cx)/rx)² + ((y-cy)/ry)² ≤ 1
    instead of polygon path testing — both faster and analytically exact.

    Parameters
    ----------
    pots     : list of Pot instances
    canvas_w : raster width;  defaults to max original_width
    canvas_h : raster height; defaults to max original_height
    plot     : render both heatmaps side-by-side if True

    Returns
    -------
    dict with keys:
        "location" : np.ndarray (H, W) — overlap counts in image space
        "aligned"  : np.ndarray (H, W) — overlap counts with centres aligned
    """
    W = canvas_w or max(p.original_width  for p in pots)
    H = canvas_h or max(p.original_height for p in pots)

    grid_loc = _build_overlap_grid_pots(pots, W, H, mode="location")
    grid_aln = _build_overlap_grid_pots(pots, W, H, mode="aligned")

    if plot:
        _plot_overlap_heatmap_pots(grid_loc, grid_aln)

    return {"location": grid_loc, "aligned": grid_aln}


def _build_overlap_grid_pots(pots: list, W: int, H: int,
                              mode: str = "location") -> "np.ndarray":
    """
    Rasterise each ellipse with the exact interior test and accumulate counts.

    mode="location" : use (x_center, y_center, x_radius, y_radius) as-is.
    mode="aligned"  : translate each ellipse centre to (W/2, H/2) before
                      testing — radii stay unchanged, only position shifts.
    """
    ys, xs   = np.mgrid[0:H, 0:W]          # (H, W) pixel coordinate grids
    anchor_x = W / 2.0
    anchor_y = H / 2.0
    grid     = np.zeros((H, W), dtype=np.int32)

    for pot in pots:
        rx = pot.x_radius
        ry = pot.y_radius
        if rx <= 0 or ry <= 0:
            continue

        if mode == "location":
            cx, cy = pot.x_center, pot.y_center
        else:                                # aligned — shift centre to anchor
            cx, cy = anchor_x, anchor_y

        # exact ellipse interior: ((x-cx)/rx)^2 + ((y-cy)/ry)^2 <= 1
        inside = ((xs - cx) / rx) ** 2 + ((ys - cy) / ry) ** 2 <= 1.0
        grid  += inside.astype(np.int32)

    return grid


def _plot_overlap_heatmap_pots(grid_loc: "np.ndarray",
                                grid_aln: "np.ndarray") -> None:
    """Render location-based and centroid-aligned pot overlap heatmaps."""
    import matplotlib.cm as cm
    DARK = "#1b1b1b"; TEXT = "#f0f0f0"; MID = "#2e2e2e"

    fig = plt.figure(figsize=(20, 10), facecolor=DARK)
    fig.suptitle("Pot ellipse overlap heatmaps", color=TEXT,
                 fontsize=13, fontweight="bold", y=0.99)

    gs = fig.add_gridspec(1, 4, wspace=0.12,
                          left=0.04, right=0.97, top=0.91, bottom=0.08,
                          width_ratios=[3, 1.2, 3, 1.2])

    def _draw_pair(ax_map, ax_hist, grid, title):
        max_ov   = int(grid.max())
        covered  = int((grid > 0).sum())
        total_px = grid.size

        ax_map.set_facecolor(DARK)
        im = ax_map.imshow(grid, origin="upper", cmap="plasma",
                           vmin=0, vmax=max(max_ov, 1),
                           aspect="equal", interpolation="nearest")
        cbar = fig.colorbar(im, ax=ax_map, pad=0.015, fraction=0.035)
        cbar.set_label("# pots overlapping", color=TEXT, fontsize=7)
        cbar.ax.tick_params(colors=TEXT, labelsize=6)
        cbar.ax.yaxis.set_major_locator(
            plt.MaxNLocator(integer=True, nbins=min(max_ov, 8))
        )
        ax_map.set_title(
            f"{title}\nmax overlap = {max_ov}  ·  covered = {covered/total_px*100:.1f}%",
            color=TEXT, fontsize=8, pad=5
        )
        ax_map.tick_params(colors=TEXT, labelsize=7)
        for sp in ax_map.spines.values():
            sp.set_edgecolor("#444")
        ax_map.set_xlabel("x (px)", color=TEXT, fontsize=7)
        ax_map.set_ylabel("y (px)", color=TEXT, fontsize=7)

        ax_hist.set_facecolor(MID)
        ax_hist.set_title("Distribution", color=TEXT, fontsize=8, pad=5)
        ax_hist.tick_params(colors=TEXT, labelsize=7)
        for sp in ax_hist.spines.values():
            sp.set_edgecolor("#444")

        counts = np.bincount(grid.ravel(), minlength=max_ov + 1)
        levels = np.arange(1, max_ov + 1)
        if len(levels):
            norm   = plt.Normalize(vmin=1, vmax=max(max_ov, 1))
            colors = cm.plasma(norm(levels))
            bars   = ax_hist.barh(levels, counts[1:], color=colors,
                                  edgecolor=DARK, height=0.7)
            for bar, cnt in zip(bars, counts[1:]):
                if cnt > 0:
                    ax_hist.text(
                        bar.get_width() + total_px * 0.003,
                        bar.get_y() + bar.get_height() / 2,
                        f"{cnt:,}", va="center", color=TEXT, fontsize=6
                    )
            ax_hist.set_yticks(levels)
            ax_hist.set_yticklabels(
                [f"{l} pot{'s' if l>1 else ''}" for l in levels],
                color=TEXT, fontsize=6
            )
            ax_hist.set_xlabel("pixel count", color=TEXT, fontsize=7)
            ax_hist.set_xlim(right=counts[1:].max() * 1.3)

    _draw_pair(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]),
               grid_loc, "Location-based  (image space)")
    _draw_pair(fig.add_subplot(gs[2]), fig.add_subplot(gs[3]),
               grid_aln, "Centroid-aligned  (shape morphology)")

    plt.savefig("pot_overlap_heatmap.png", dpi=140, bbox_inches="tight",
                facecolor=DARK)
    plt.show()


def _plot_pot_population(per_pot, pop_stats, outliers,
                         orientations, nn_distances) -> None:
    GREEN  = "#4CAF50"; DARK = "#1b1b1b"; MID = "#2e2e2e"
    ACCENT = "#81C784"; RED  = "#EF9A9A"; TEXT = "#f0f0f0"; ORANGE = "#FFB74D"

    n = len(per_pot)
    fig = plt.figure(figsize=(20, 14), facecolor=DARK)
    fig.suptitle(f"Pot population analysis  ·  {n} pots",
                 color=TEXT, fontsize=15, fontweight="bold", y=0.99)

    gs = fig.add_gridspec(3, 4, hspace=0.52, wspace=0.38,
                          left=0.05, right=0.97, top=0.94, bottom=0.05)

    def style(ax, title):
        ax.set_facecolor(MID); ax.set_title(title, color=TEXT, fontsize=9, pad=6)
        ax.tick_params(colors=TEXT, labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor("#444")

    def hist_with_stats(ax, attr, xlabel, color=GREEN):
        vals = np.array([m[attr] for m in per_pot], dtype=float)
        s    = pop_stats[attr]
        ax.hist(vals, bins="auto", color=color, edgecolor=DARK, alpha=0.85)
        ax.axvline(s["mean"],   color="white", lw=1.3, ls="--", label="mean")
        ax.axvline(s["median"], color=ORANGE,  lw=1.3, ls=":",  label="median")
        out_vals = vals[outliers.get(attr, [])]
        if len(out_vals):
            ymax = ax.get_ylim()[1]
            ax.scatter(out_vals, np.zeros_like(out_vals) + ymax * 0.05,
                       color=RED, s=30, zorder=4, marker="x", label="outlier")
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
        ax.set_xlabel(xlabel, color=TEXT, fontsize=7)
        ax.set_ylabel("count",  color=TEXT, fontsize=7)
        s_ = pop_stats[attr]
        ax.text(0.97, 0.95, f"skew={s_['skewness']:.2f}\nkurt={s_['kurtosis']:.2f}",
                transform=ax.transAxes, color=ACCENT, fontsize=6.5,
                va="top", ha="right")

    # ── row 0: size distributions ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0]); style(ax, "Area distribution")
    hist_with_stats(ax, "area", "area (px²)")

    ax = fig.add_subplot(gs[0, 1]); style(ax, "rx distribution")
    hist_with_stats(ax, "x_radius", "rx (px)", ACCENT)

    ax = fig.add_subplot(gs[0, 2]); style(ax, "ry distribution")
    hist_with_stats(ax, "y_radius", "ry (px)", ORANGE)

    ax = fig.add_subplot(gs[0, 3]); style(ax, "Relative area distribution")
    hist_with_stats(ax, "relative_area", "area / image area", GREEN)

    # ── row 1: shape ──────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 0]); style(ax, "Eccentricity distribution")
    hist_with_stats(ax, "eccentricity", "eccentricity  (0=circle, 1=flat)", GREEN)

    ax = fig.add_subplot(gs[1, 1]); style(ax, "Aspect ratio distribution")
    hist_with_stats(ax, "aspect_ratio", "rx / ry", ACCENT)

    ax = fig.add_subplot(gs[1, 2]); style(ax, "Orientation counts")
    style(ax, "Orientation counts")
    ori_labels = list(orientations.keys())
    ori_vals   = list(orientations.values())
    ori_colors = [ACCENT, ORANGE, "white"]
    bars = ax.bar(ori_labels, ori_vals, color=ori_colors, edgecolor=DARK, width=0.5)
    for bar, val in zip(bars, ori_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                str(val), ha="center", color=TEXT, fontsize=9)
    ax.set_ylabel("count", color=TEXT, fontsize=7)

    ax = fig.add_subplot(gs[1, 3]); style(ax, "rx vs ry  (shape scatter)")
    rx_vals  = np.array([m["x_radius"] for m in per_pot])
    ry_vals  = np.array([m["y_radius"] for m in per_pot])
    out_set  = set(outliers.get("x_radius", []) + outliers.get("y_radius", []))
    normal   = [i for i in range(n) if i not in out_set]
    out_list = list(out_set)
    if normal:
        ax.scatter(rx_vals[normal], ry_vals[normal],
                   color=GREEN, s=22, alpha=0.75, edgecolors="none")
    if out_list:
        ax.scatter(rx_vals[out_list], ry_vals[out_list],
                   color=RED, s=35, marker="x", label="outlier", zorder=4)
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    # identity line: rx == ry means circle
    lim = max(rx_vals.max(), ry_vals.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="#555", lw=0.8, ls="--", label="circle")
    ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.set_xlabel("rx (px)", color=TEXT, fontsize=7)
    ax.set_ylabel("ry (px)", color=TEXT, fontsize=7)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)

    # ── row 2: spatial ────────────────────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 0]); style(ax, "Centre positions (relative)")
    areas    = np.array([m["area"] for m in per_pot])
    x_rel    = np.array([m["x_center_rltv"] for m in per_pot])
    y_rel    = np.array([m["y_center_rltv"] for m in per_pot])
    out_sp   = set(outliers.get("x_center_rltv", []) + outliers.get("y_center_rltv", []))
    norm_sp  = [i for i in range(n) if i not in out_sp]
    out_sp_l = list(out_sp)
    sc = ax.scatter(x_rel[norm_sp], y_rel[norm_sp],
                    c=areas[norm_sp], cmap="Greens", s=35,
                    edgecolors=ACCENT, lw=0.4, zorder=3)
    if out_sp_l:
        ax.scatter(x_rel[out_sp_l], y_rel[out_sp_l],
                   color=RED, s=45, marker="x", zorder=4)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("area (px²)", color=TEXT, fontsize=6)
    cbar.ax.tick_params(colors=TEXT, labelsize=6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.invert_yaxis()
    ax.set_xlabel("x  (relative)", color=TEXT, fontsize=7)
    ax.set_ylabel("y  (relative)", color=TEXT, fontsize=7)

    ax = fig.add_subplot(gs[2, 1]); style(ax, "Centre density heatmap")
    h, xedges, yedges = np.histogram2d(x_rel, y_rel, bins=12,
                                        range=[[0,1],[0,1]])
    im = ax.imshow(h.T, origin="upper", extent=[0,1,0,1],
                   cmap="plasma", aspect="equal", interpolation="bilinear")
    cbar2 = fig.colorbar(im, ax=ax, pad=0.02)
    cbar2.set_label("pot count", color=TEXT, fontsize=6)
    cbar2.ax.tick_params(colors=TEXT, labelsize=6)
    ax.set_xlabel("x  (relative)", color=TEXT, fontsize=7)
    ax.set_ylabel("y  (relative)", color=TEXT, fontsize=7)

    ax = fig.add_subplot(gs[2, 2]); style(ax, "Area vs Eccentricity")
    ecc = np.array([m["eccentricity"] for m in per_pot])
    out_ae  = set(outliers.get("area", []) + outliers.get("eccentricity", []))
    norm_ae = [i for i in range(n) if i not in out_ae]
    out_ae_l= list(out_ae)
    if norm_ae:
        ax.scatter(areas[norm_ae], ecc[norm_ae],
                   color=GREEN, s=22, alpha=0.75, edgecolors="none")
    if out_ae_l:
        ax.scatter(areas[out_ae_l], ecc[out_ae_l],
                   color=RED, s=35, marker="x", label="outlier", zorder=4)
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.set_xlabel("area (px²)",   color=TEXT, fontsize=7)
    ax.set_ylabel("eccentricity", color=TEXT, fontsize=7)

    ax = fig.add_subplot(gs[2, 3]); style(ax, "Nearest-neighbour distances")
    ax.hist(nn_distances, bins="auto", color=ORANGE, edgecolor=DARK, alpha=0.85)
    ax.axvline(nn_distances.mean(), color="white", lw=1.3, ls="--", label="mean")
    ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.set_xlabel("distance (px)", color=TEXT, fontsize=7)
    ax.set_ylabel("count",         color=TEXT, fontsize=7)

    plt.savefig("pot_population_report.png", dpi=140, bbox_inches="tight",
                facecolor=DARK)
    plt.show()

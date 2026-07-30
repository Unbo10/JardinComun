import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
from collections import defaultdict
from scipy import stats as _stats
from matplotlib.path import Path as MplPath


# ── matching ─────────────────────────────────────────────────────────────────

def _match_by_collection(plants: list, pots: list) -> dict:
    """
    Group plants and pots by collection_id, then pair them by index order
    within each collection.

    Returns
    -------
    dict with keys:
        "pairs"           : list of (Plant, Pot) tuples
        "unmatched_plants": list of Plants with no Pot counterpart
        "unmatched_pots"  : list of Pots with no Plant counterpart
    """
    plant_groups = defaultdict(list)
    pot_groups   = defaultdict(list)

    for p in plants:
        plant_groups[p.collection_id].append(p)
    for p in pots:
        pot_groups[p.collection_id].append(p)

    all_collection_ids = set(plant_groups) | set(pot_groups)

    pairs            = []
    unmatched_plants = []
    unmatched_pots   = []

    for cid in all_collection_ids:
        col_plants = plant_groups.get(cid, [])
        col_pots   = pot_groups.get(cid,   [])
        n_pairs    = min(len(col_plants), len(col_pots))

        pairs += list(zip(col_plants[:n_pairs], col_pots[:n_pairs]))
        unmatched_plants += col_plants[n_pairs:]
        unmatched_pots   += col_pots[n_pairs:]

    return {
        "pairs":            pairs,
        "unmatched_plants": unmatched_plants,
        "unmatched_pots":   unmatched_pots,
    }


# ── per-pair geometry ─────────────────────────────────────────────────────────

def _pair_measurements(plant, pot) -> dict:
    """Compute all cross-geometry scalars for one Plant–Pot pair."""

    # ── centroids ────────────────────────────────────────────────────────────
    plant_cx, plant_cy = plant._centroid()
    pot_cx,   pot_cy   = pot.x_center, pot.y_center

    dx     = plant_cx - pot_cx
    dy     = plant_cy - pot_cy
    offset = math.hypot(dx, dy)
    angle  = math.degrees(math.atan2(dy, dx))   # [-180, 180], 0 = rightward

    # normalise offset by pot major radius so it's scale-independent
    major_r        = max(pot.x_radius, pot.y_radius)
    relative_offset = offset / major_r if major_r > 0 else float("inf")

    # ── size relationship ────────────────────────────────────────────────────
    plant_area = plant._area()
    pot_area   = math.pi * pot.x_radius * pot.y_radius
    area_ratio = plant_area / pot_area if pot_area > 0 else float("inf")

    plant_radii     = plant._radii()
    plant_mean_r    = float(np.mean(plant_radii))
    radius_ratio    = plant_mean_r / major_r if major_r > 0 else float("inf")

    # ── bounding-box corners inside pot ellipse ──────────────────────────────
    verts = plant.vertices
    xs    = [v[0] for v in verts]
    ys    = [v[1] for v in verts]
    bb_corners = [
        (min(xs), min(ys)), (max(xs), min(ys)),
        (max(xs), max(ys)), (min(xs), max(ys)),
    ]
    corners_inside = sum(
        ((cx - pot_cx) / pot.x_radius) ** 2 + ((cy - pot_cy) / pot.y_radius) ** 2 <= 1
        for cx, cy in bb_corners
        if pot.x_radius > 0 and pot.y_radius > 0
    )
    bb_fit_ratio = corners_inside / 4          # 0.0 – 1.0

    # ── shape compatibility ──────────────────────────────────────────────────
    bb_w  = max(xs) - min(xs)
    bb_h  = max(ys) - min(ys)
    plant_aspect = bb_w / bb_h if bb_h > 0 else float("inf")
    pot_aspect   = pot.x_radius / pot.y_radius if pot.y_radius > 0 else float("inf")
    aspect_diff  = abs(plant_aspect - pot_aspect)

    # ── IoU via rasterisation ────────────────────────────────────────────────
    iou, plant_cov, pot_cov = _pair_iou(plant, pot)

    return {
        # centroid
        "offset_px":         offset,
        "offset_angle_deg":  angle,
        "relative_offset":   relative_offset,
        # size
        "area_ratio":        area_ratio,
        "radius_ratio":      radius_ratio,
        "bb_fit_ratio":      bb_fit_ratio,
        # shape
        "plant_aspect":      plant_aspect,
        "pot_aspect":        pot_aspect,
        "aspect_diff":       aspect_diff,
        # overlap
        "iou":               iou,
        "plant_coverage":    plant_cov,
        "pot_coverage":      pot_cov,
    }


def _pair_iou(plant, pot) -> tuple[float, float, float]:
    """
    Rasterise plant polygon and pot ellipse onto a shared local canvas
    (union bounding box of both shapes) and compute pixel-level IoU,
    plant coverage, and pot coverage.
    """
    # local canvas bounds — union of both bounding boxes
    verts  = plant.vertices
    xs     = [v[0] for v in verts]
    ys     = [v[1] for v in verts]

    x_min = int(min(min(xs), pot.x_center - pot.x_radius)) - 2
    x_max = int(max(max(xs), pot.x_center + pot.x_radius)) + 2
    y_min = int(min(min(ys), pot.y_center - pot.y_radius)) - 2
    y_max = int(max(max(ys), pot.y_center + pot.y_radius)) + 2

    W = x_max - x_min
    H = y_max - y_min

    if W <= 0 or H <= 0:
        return 0.0, 0.0, 0.0

    # pixel grids in local space
    ys_grid, xs_grid = np.mgrid[y_min:y_max, x_min:x_max]
    pts_flat         = np.column_stack([xs_grid.ravel(), ys_grid.ravel()])

    # plant mask — polygon
    path         = MplPath(list(verts) + [verts[0]])
    plant_mask   = path.contains_points(pts_flat).reshape(H, W)

    # pot mask — exact ellipse equation
    pot_mask = (
        ((xs_grid - pot.x_center) / pot.x_radius) ** 2 +
        ((ys_grid - pot.y_center) / pot.y_radius) ** 2
    ) <= 1.0

    intersection = (plant_mask & pot_mask).sum()
    union        = (plant_mask | pot_mask).sum()

    iou         = intersection / union        if union        > 0 else 0.0
    plant_cov   = intersection / plant_mask.sum() if plant_mask.sum() > 0 else 0.0
    pot_cov     = intersection / pot_mask.sum()   if pot_mask.sum()   > 0 else 0.0

    return float(iou), float(plant_cov), float(pot_cov)


# ── population analysis ───────────────────────────────────────────────────────

_PAIR_ATTRS = [
    "offset_px", "relative_offset", "area_ratio", "radius_ratio",
    "bb_fit_ratio", "aspect_diff", "iou", "plant_coverage", "pot_coverage",
]

def analyse_plant_pot(plants: list, pots: list, plot: bool = True) -> dict:
    """
    Cross-analyse a collection of Plant and Pot instances.

    Plants and pots are matched by collection_id, paired by index order within
    each collection.  Unmatched instances are reported but excluded from
    geometric analysis.

    Parameters
    ----------
    plants : list of Plant
    pots   : list of Pot
    plot   : render the full dashboard if True

    Returns
    -------
    dict with keys:
        "pairs"            : list of (Plant, Pot)
        "unmatched_plants" : list of unpaired Plants
        "unmatched_pots"   : list of unpaired Pots
        "per_pair"         : list of measurement dicts
        "stats"            : descriptive stats per attribute
        "outliers"         : {attr: [pair indices]}
    """
    matched          = _match_by_collection(plants, pots)
    pairs            = matched["pairs"]
    unmatched_plants = matched["unmatched_plants"]
    unmatched_pots   = matched["unmatched_pots"]

    print(f"[plant-pot] {len(pairs)} pairs matched  |  "
          f"{len(unmatched_plants)} unmatched plants  |  "
          f"{len(unmatched_pots)} unmatched pots")

    if not pairs:
        return {**matched, "per_pair": [], "stats": {}, "outliers": {}}

    # ── per-pair measurements ─────────────────────────────────────────────────
    per_pair = [_pair_measurements(pl, po) for pl, po in pairs]

    # ── descriptive stats ─────────────────────────────────────────────────────
    population_stats = {}
    for attr in _PAIR_ATTRS:
        vals = np.array([m[attr] for m in per_pair], dtype=float)
        population_stats[attr] = {
            "min":      float(vals.min()),
            "max":      float(vals.max()),
            "mean":     float(vals.mean()),
            "median":   float(np.median(vals)),
            "std":      float(vals.std()),
            "variance": float(vals.var()),
            "skewness": float(_stats.skew(vals)),
            "kurtosis": float(_stats.kurtosis(vals)),
        }

    # ── outlier flagging (|z| > 2) ────────────────────────────────────────────
    outliers = {}
    for attr in _PAIR_ATTRS:
        vals = np.array([m[attr] for m in per_pair], dtype=float)
        z    = np.abs(_stats.zscore(vals)) if len(vals) > 1 else np.zeros(len(vals))
        outliers[attr] = [i for i, zi in enumerate(z) if zi > 2]

    result = {
        "pairs":            pairs,
        "unmatched_plants": unmatched_plants,
        "unmatched_pots":   unmatched_pots,
        "per_pair":         per_pair,
        "stats":            population_stats,
        "outliers":         outliers,
    }

    if plot:
        _plot_plant_pot(per_pair, population_stats, outliers, pairs)

    return result


# ── plotting ──────────────────────────────────────────────────────────────────

def _plot_plant_pot(per_pair, pop_stats, outliers, pairs) -> None:
    GREEN  = "#4CAF50"; DARK = "#1b1b1b"; MID = "#2e2e2e"
    ACCENT = "#81C784"; RED  = "#EF9A9A"; TEXT = "#f0f0f0"; ORANGE = "#FFB74D"

    fig = plt.figure(figsize=(22, 16), facecolor=DARK)
    fig.suptitle(f"Plant–Pot cross analysis  ·  {len(per_pair)} pairs",
                 color=TEXT, fontsize=14, fontweight="bold", y=0.99)

    gs = fig.add_gridspec(3, 4, hspace=0.50, wspace=0.38,
                          left=0.05, right=0.97, top=0.94, bottom=0.05)

    def style(ax, title):
        ax.set_facecolor(MID)
        ax.set_title(title, color=TEXT, fontsize=9, pad=6)
        ax.tick_params(colors=TEXT, labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor("#444")

    def hist_attr(ax, attr, xlabel, color=GREEN):
        vals = np.array([m[attr] for m in per_pair], dtype=float)
        s    = pop_stats[attr]
        ax.hist(vals, bins="auto", color=color, edgecolor=DARK, alpha=0.85)
        ax.axvline(s["mean"],   color="white", lw=1.3, ls="--", label="mean")
        ax.axvline(s["median"], color=ORANGE,  lw=1.3, ls=":",  label="median")
        out_idx = outliers.get(attr, [])
        if out_idx:
            ax.scatter(vals[out_idx],
                       np.full(len(out_idx), ax.get_ylim()[1] * 0.05),
                       color=RED, s=30, marker="x", zorder=4, label="outlier")
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
        ax.set_xlabel(xlabel, color=TEXT, fontsize=7)
        ax.set_ylabel("count", color=TEXT, fontsize=7)
        ax.text(0.97, 0.95, f"skew={s['skewness']:.2f}\nkurt={s['kurtosis']:.2f}",
                transform=ax.transAxes, color=ACCENT, fontsize=6.5,
                va="top", ha="right")

    # ── row 0: centroid offset distributions ─────────────────────────────────
    ax = fig.add_subplot(gs[0, 0]); style(ax, "Centroid offset (px)")
    hist_attr(ax, "offset_px", "offset (px)", GREEN)

    ax = fig.add_subplot(gs[0, 1]); style(ax, "Relative offset (offset / pot major r)")
    hist_attr(ax, "relative_offset", "relative offset", ACCENT)

    # offset direction rose chart
    ax = fig.add_subplot(gs[0, 2], projection="polar")
    ax.set_facecolor(MID)
    ax.set_title("Offset direction", color=TEXT, fontsize=9, pad=12)
    ax.tick_params(colors=TEXT, labelsize=6)
    angles_rad = np.radians([m["offset_angle_deg"] for m in per_pair])
    bins       = np.linspace(-np.pi, np.pi, 25)
    counts, edges = np.histogram(angles_rad, bins=bins)
    width      = edges[1] - edges[0]
    centers    = (edges[:-1] + edges[1:]) / 2
    bars       = ax.bar(centers, counts, width=width, color=GREEN,
                        edgecolor=DARK, alpha=0.85)
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(1)
    ax.title.set_color(TEXT)

    # offset vector scatter — all offsets as arrows from origin
    ax = fig.add_subplot(gs[0, 3]); style(ax, "Offset vectors (plant − pot centre)")
    dxs = [m["offset_px"] * np.cos(np.radians(m["offset_angle_deg"])) for m in per_pair]
    dys = [m["offset_px"] * np.sin(np.radians(m["offset_angle_deg"])) for m in per_pair]
    out_set = set(outliers.get("offset_px", []))
    normal  = [i for i in range(len(per_pair)) if i not in out_set]
    out_lst = list(out_set)
    ax.scatter([dxs[i] for i in normal], [dys[i] for i in normal],
               color=GREEN, s=18, alpha=0.7, edgecolors="none")
    if out_lst:
        ax.scatter([dxs[i] for i in out_lst], [dys[i] for i in out_lst],
                   color=RED, s=35, marker="x", zorder=4, label="outlier")
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.axhline(0, color="#555", lw=0.7); ax.axvline(0, color="#555", lw=0.7)
    ax.set_xlabel("Δx (px)", color=TEXT, fontsize=7)
    ax.set_ylabel("Δy (px)", color=TEXT, fontsize=7)

    # ── row 1: size & overlap distributions ──────────────────────────────────
    ax = fig.add_subplot(gs[1, 0]); style(ax, "Area ratio (plant / pot)")
    hist_attr(ax, "area_ratio", "area ratio", ORANGE)

    ax = fig.add_subplot(gs[1, 1]); style(ax, "IoU")
    hist_attr(ax, "iou", "IoU", GREEN)

    ax = fig.add_subplot(gs[1, 2]); style(ax, "Plant coverage (plant ∩ pot / plant)")
    hist_attr(ax, "plant_coverage", "plant coverage ratio", ACCENT)

    ax = fig.add_subplot(gs[1, 3]); style(ax, "Pot coverage (plant ∩ pot / pot)")
    hist_attr(ax, "pot_coverage", "pot coverage ratio", ORANGE)

    # ── row 2: correlations & pair overlay sample ─────────────────────────────
    ax = fig.add_subplot(gs[2, 0]); style(ax, "IoU vs centroid offset")
    ious    = np.array([m["iou"]       for m in per_pair])
    offsets = np.array([m["offset_px"] for m in per_pair])
    areas_r = np.array([m["area_ratio"]for m in per_pair])
    out_iou = set(outliers.get("iou", []) + outliers.get("offset_px", []))
    norm_i  = [i for i in range(len(per_pair)) if i not in out_iou]
    ax.scatter(offsets[norm_i], ious[norm_i],
               color=GREEN, s=18, alpha=0.7, edgecolors="none")
    if list(out_iou):
        ax.scatter(offsets[list(out_iou)], ious[list(out_iou)],
                   color=RED, s=35, marker="x", zorder=4, label="outlier")
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.set_xlabel("offset (px)",  color=TEXT, fontsize=7)
    ax.set_ylabel("IoU",          color=TEXT, fontsize=7)

    ax = fig.add_subplot(gs[2, 1]); style(ax, "Area ratio vs IoU")
    out_ar = set(outliers.get("area_ratio", []) + outliers.get("iou", []))
    norm_a = [i for i in range(len(per_pair)) if i not in out_ar]
    ax.scatter(areas_r[norm_a], ious[norm_a],
               color=ACCENT, s=18, alpha=0.7, edgecolors="none")
    if list(out_ar):
        ax.scatter(areas_r[list(out_ar)], ious[list(out_ar)],
                   color=RED, s=35, marker="x", zorder=4, label="outlier")
        ax.legend(fontsize=6, labelcolor=TEXT, facecolor=MID, edgecolor="#444")
    ax.set_xlabel("area ratio",   color=TEXT, fontsize=7)
    ax.set_ylabel("IoU",          color=TEXT, fontsize=7)

    # correlation matrix
    ax = fig.add_subplot(gs[2, 2]); style(ax, "Correlation matrix")
    corr_attrs = ["offset_px", "relative_offset", "area_ratio",
                  "iou", "plant_coverage", "pot_coverage", "aspect_diff"]
    short      = ["offset", "rel_off", "area_r", "IoU", "pl_cov", "po_cov", "asp_d"]
    mat  = np.array([[m[a] for a in corr_attrs] for m in per_pair], dtype=float)
    corr = np.corrcoef(mat.T)
    im   = ax.imshow(corr, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ticks = range(len(corr_attrs))
    ax.set_xticks(ticks); ax.set_xticklabels(short, rotation=35,
                                              ha="right", color=TEXT, fontsize=6)
    ax.set_yticks(ticks); ax.set_yticklabels(short, color=TEXT, fontsize=6)
    for i in range(len(corr_attrs)):
        for j in range(len(corr_attrs)):
            ax.text(j, i, f"{corr[i,j]:.2f}", ha="center", va="center",
                    fontsize=5, color="black" if abs(corr[i,j]) > 0.4 else TEXT)
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
    cbar.ax.tick_params(colors=TEXT, labelsize=5)

    # pair overlay sample — up to 6 random pairs drawn on their local canvas
    ax = fig.add_subplot(gs[2, 3]); style(ax, "Pair overlay sample (up to 6)")
    ax.set_aspect("equal")
    sample_n = min(6, len(pairs))
    sample_i = np.random.choice(len(pairs), sample_n, replace=False)
    palette  = plt.cm.Set2(np.linspace(0, 1, sample_n))
    for k, idx in enumerate(sample_i):
        plant_s, pot_s = pairs[idx]
        col = palette[k]
        # plant polygon
        vx = [v[0] for v in plant_s.vertices] + [plant_s.vertices[0][0]]
        vy = [v[1] for v in plant_s.vertices] + [plant_s.vertices[0][1]]
        ax.fill(vx[:-1], vy[:-1], color=col, alpha=0.15)
        ax.plot(vx, vy, color=col, lw=1.0)
        # pot ellipse
        ell = mpatches.Ellipse(
            (pot_s.x_center, pot_s.y_center),
            2 * pot_s.x_radius, 2 * pot_s.y_radius,
            linewidth=1.2, edgecolor=col, facecolor="none", linestyle="--"
        )
        ax.add_patch(ell)
        # centroid dot + pot centre dot
        pcx, pcy = plant_s._centroid()
        ax.plot(pcx, pcy, "o", color=col, ms=4, zorder=4)
        ax.plot(pot_s.x_center, pot_s.y_center, "+", color=col, ms=6, mew=1.5, zorder=4)
    ax.invert_yaxis()
    ax.set_xlabel("x (px)", color=TEXT, fontsize=7)
    ax.set_ylabel("y (px)", color=TEXT, fontsize=7)
    legend_els = [
        mpatches.Patch(facecolor="grey", alpha=0.4, label="plant polygon"),
        mpatches.Patch(facecolor="none", edgecolor="grey",
                       linestyle="--", label="pot ellipse"),
    ]
    ax.legend(handles=legend_els, fontsize=6, labelcolor=TEXT,
              facecolor=MID, edgecolor="#444")

    # plt.savefig("plant_pot_cross_analysis.png", dpi=140, bbox_inches="tight",
                # facecolor=DARK)
    plt.show()

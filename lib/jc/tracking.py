"""Time-tracking pots across dates: any alignment paired with any assignment.

Two independent choices, so four pipelines:

- **alignment** puts the target pots into the template's coordinate frame.
  ``'affine'`` fits ``cv2.estimateAffine2D`` to the reference points shared by the two
  images; ``'cpd'`` runs rigid Coherent Point Drift on the pot centroids themselves and
  needs no markers at all.
- **assignment** turns the aligned clouds into pot-to-pot links. ``'hungarian'`` solves a
  padded linear assignment on Euclidean distance; ``'rrwm'`` solves a quadratic assignment
  that also scores how the *edges* between neighbouring pots agree.

Both assignments emit the **same padded index convention**, so they are drop-in
substitutes for one another and for the notebook cells this was ported from:

    rows 0..n-1     real template pots        cols 0..m-1     real target pots
    rows n..n+m-1   dummy ("new pot")         cols m..m+n-1   dummy ("disappeared")

`track` runs one image pair. `evaluate` runs every labelled date pair in a parser and
pools the metrics -- F1 by survey gap only exists across pairs, which is why the entry
point takes the whole parser rather than a single pair.

Error taxonomy, because a single pooled error rate hides the one that matters. Every
failure on a link that *should* exist is either a swap or a miss, and the two behave
completely differently downstream:

- **swap**     linked to the wrong pot while the right one was present. Silently splices
               another plant's measurements into a growth series. Denominator: gt_links.
- **miss**     sent to a dummy column while the right one was present. Leaves a visible
               hole you can drop or interpolate. Denominator: gt_links.
- **spurious** linked to some pot although this one had died. Gives a dead seedling a
               phantom tail. Denominator: **dropouts**, not gt_links -- a spurious link is
               impossible where the pot was still there, and dividing by gt_links instead
               understates it by roughly 16x on this dataset.

Deliberately keeps ``cv2``, ``pycpd`` and ``pygmtools`` as function-local imports so the
module loads without them, the same way ``eval_stitch`` stays free of stardist.
"""
import itertools
import time

import numpy as np
import scipy.optimize

ALIGNMENTS: tuple[str, ...] = ('affine', 'cpd')
ASSIGNMENTS: tuple[str, ...] = ('hungarian', 'rrwm')

#*Defaults established by the sweeps in utils.ipynb: p_val peaks at 0.75x the median
#*nearest-neighbour spacing (plateau 0.75-1.25x), and CPD's w ties for best accuracy over
#*0.10-0.20 with the lowest held-out-marker reprojection at 0.10.
P_VAL_MULT: float = 0.75
CPD_W: float = 0.10


def build_cost_matrix(
    template_pots_arr: np.ndarray,
    target_pots_arr: np.ndarray,
    padding: bool = False,
    p_val: float | None = None,
    prob: np.ndarray | None = None,
) -> np.ndarray:
    """
    Builds the cost matrix of any two-graph or two-image (template and target) arrangement with or without padding. The cost is measured as the distance between two nodes or centroid entries from `template_pots_arr` (node_i) and `target_pots_arr` (node_j) (assumed to have undergone a transformation to match the coordinate system of the former), such that C[i, j] = dist(node_i, node_j).

    In case there is padding, with n = len(template_pots_arr) and m = len(target_pots_arr), the original no-padding matrix is extended by two diagonal matrices P (both filled with `p` in its diagonal and P_t being n x n and P_b being m x m) and filled with a 0 m x n matrix as follows:
    M = | C  P_t|
        |P_b  0 |

    `prob` (optional) replaces the geometric cost by a probabilistic one: pass an (n, m)
    soft-correspondence matrix -- e.g. `reg.P.T` from a CPD run set up as
    RigidRegistration(X=template, Y=target), since pycpd stores P as (source, target) --
    and the cost becomes C[i, j] = -log(prob[i, j]). The matching then inherits CPD's own
    outlier model (its `w` term) instead of raw Euclidean geometry. The coordinate arrays
    are still required, but only to size the matrix.
    """
    n: int = len(template_pots_arr)
    m: int = len(target_pots_arr)

    if prob is None:
        #*Reshaped because callers hand over either (k, 2) or the cv2-friendly (k, 1, 2).
        template_xy: np.ndarray = np.asarray(template_pots_arr, dtype=float).reshape(n, -1)
        target_xy: np.ndarray = np.asarray(target_pots_arr, dtype=float).reshape(m, -1)
        C: np.ndarray = np.linalg.norm(template_xy[:, None, :] - target_xy[None, :, :], axis=2)
    else:
        if prob.shape != (n, m):
            raise ValueError(
                f"`prob` must be ({n}, {m}) = (n_template, n_target); got {prob.shape}. "
                "pycpd's reg.P is (source, target), so pass reg.P.T when X=template, Y=target."
            )
        C: np.ndarray = -np.log(np.asarray(prob, dtype=float) + 1e-12)

    if padding:
        if p_val is None:
            if prob is None:
                #*Dropout cost = half the median nearest-neighbour spacing between template pots.
                _nn = np.linalg.norm(template_xy[:, None, :] - template_xy[None, :, :], axis=2)
                np.fill_diagonal(_nn, np.inf)
                p_val: float = np.median(_nn.min(axis=1)) / 2
            else:
                #*-log(1/m) is the cost of a correspondence no better than uniform chance,
                #*so anything vaguer than "could be any target" is sent to a dummy instead.
                p_val: float = -np.log(1.0 / m)
        p_top = np.full((n, n), 1e9)      #*template i drops out via its own dummy column (diagonal cost p_val)
        p_bottom = np.full((m, m), 1e9)   #*target j appears as new via its own dummy row (diagonal cost p_val)
        np.fill_diagonal(p_top, p_val)
        np.fill_diagonal(p_bottom, p_val)
        Z = np.zeros((m, n))              #*dummy->dummy block; shape (m, n) keeps M square when n != m
        M = np.block([[C,    p_top],
                    [p_bottom, Z]])
        return M

    return C


def median_nn(pts: np.ndarray) -> float:
    """Median nearest-neighbour spacing: the natural unit for this bed ("one slot").

    Everything geometric is reported as a multiple of this rather than in pixels, because
    pixels are meaningless across cameras and terraces while a slot is exactly the scale at
    which a pot starts being confusable with its neighbour.
    """
    d: np.ndarray = build_cost_matrix(pts, pts)
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


#***Alignment***
def _align_affine(template_points: list, target_points: list, target_pots_arr: np.ndarray):
    """Marker-based affine. Returns (moved_pots, None) or (None, None) if unusable.

    Reference markers matched by collection_id rather than by sorting both lists: if one
    survey is missing a marker the sorted lists would silently pair up different physical
    points and the affine would be fitted to garbage.

    Note this fits 6 DOF to (usually) 4 points, so marker noise can be absorbed as a
    non-physical shear; `cv2.estimateAffinePartial2D` would be the more constrained choice.
    Kept as the cell had it so the two stay comparable.
    """
    import cv2

    template_by_id: dict = {p.collection_id: p for p in (template_points or []) if p.collection_id is not None}
    target_by_id: dict = {p.collection_id: p for p in (target_points or []) if p.collection_id is not None}
    shared_ids: list[str] = sorted(set(template_by_id) & set(target_by_id), key=int)
    if len(shared_ids) < 3:               #*cv2 needs 3 correspondences for an affine
        return None, None

    template_points_arr: np.ndarray = np.asarray(
        [[template_by_id[i].x_abs, template_by_id[i].y_abs] for i in shared_ids], dtype=float)
    target_points_arr: np.ndarray = np.asarray(
        [[target_by_id[i].x_abs, target_by_id[i].y_abs] for i in shared_ids], dtype=float)

    #*target -> template, because what we need is the target pots expressed in the template's
    #*coordinate system (the reverse direction would move the template onto the target).
    Aff2D, inliers = cv2.estimateAffine2D(target_points_arr, template_points_arr)
    if Aff2D is None:
        return None, None
    moved: np.ndarray = cv2.transform(target_pots_arr.reshape(-1, 1, 2), Aff2D).squeeze(1)
    return moved, {'n_markers': len(shared_ids), 'n_inliers': int(inliers.sum()) if inliers is not None else None}


def _align_cpd(template_pots_arr: np.ndarray, target_pots_arr: np.ndarray, w: float):
    """Rigid Coherent Point Drift on the pot centroids. Returns (moved_pots, info).

    pycpd convention: X is the FIXED cloud, Y is the one being MOVED, and register() returns
    TY = the transformed Y. Passing X=template, Y=target therefore makes moved[j] the
    position of target_pots[j] in template coordinates -- the convention build_cost_matrix
    expects, and what keeps col_j a valid index into target_pots downstream.

    The coordinates MUST be normalized first. pycpd's outlier term is
      (2*pi*sigma2)^(D/2) * w/(1-w) * M/N
    with no bounding-volume normalization, so in raw pixels (sigma2 starts around 1e6) it
    dwarfs every Gaussian term: any w > 0 makes CPD declare all points outliers and the fit
    collapses to s = 0. Normalizing both clouds by the template's centroid and RMS radius is
    what makes `w` usable at all; the result is mapped back to pixels right after.

    `info` carries (s, R, t) in NORMALIZED space plus the centroid/scale, which is what lets
    a caller push the reference points through the same transform -- CPD never sees them, so
    their reprojection error is an honest, label-free check on the alignment.
    """
    from pycpd import RigidRegistration

    centroid: np.ndarray = template_pots_arr.mean(axis=0)
    scale: float = np.sqrt(((template_pots_arr - centroid) ** 2).sum(axis=1).mean())

    reg = RigidRegistration(
        X=(template_pots_arr - centroid) / scale,
        Y=(target_pots_arr - centroid) / scale,
        w=w,              #*expected fraction of pots with no counterpart (added, removed or missed)
        tolerance=1e-6,   #*absolute threshold on the objective, meaningful now that it is O(1)
    )
    moved, (s_reg, R_reg, t_reg) = reg.register()
    moved = moved * scale + centroid      #*back into pixel coordinates
    return moved, {'s': float(s_reg), 'R': R_reg, 't': t_reg, 'centroid': centroid,
                   'scale': scale, 'iterations': int(reg.iteration),
                   'sigma_px': float(np.sqrt(reg.sigma2) * scale), 'P': reg.P}


def reproject(points_arr: np.ndarray, info: dict) -> np.ndarray:
    """Push arbitrary points through a CPD transform, for held-out-marker reprojection.

    pycpd's rigid model is TY = s * Y @ R + t, applied in the normalized frame.
    """
    norm: np.ndarray = (points_arr - info['centroid']) / info['scale']
    return (info['s'] * norm @ info['R'] + info['t']) * info['scale'] + info['centroid']


#***Assignment***
#*both return the same padded (row_ind, col_ind)
def _assign_hungarian(template_pots_arr: np.ndarray, transformed_pots: np.ndarray,
                      p_val: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Padded linear assignment: a (n + m) x (n + m) matrix whose extra rows and columns are
    dummies signaling whether a pot disappeared or a new one appeared."""
    M: np.ndarray = build_cost_matrix(template_pots_arr, transformed_pots, padding=True, p_val=p_val)
    return scipy.optimize.linear_sum_assignment(M)


def _assign_rrwm(template_pots_arr: np.ndarray, transformed_pots: np.ndarray, *,
                 sigma_u_mult: float = 4.0, sigma_e_mult: float = 3.0,
                 edge_w: float = 1 / 4, d_max_mult: float = 1.5,
                 s_floor: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Quadratic assignment via Reweighted Random Walks, reformatted to the padded convention.

    Unlike the Hungarian, this scores edges too: a candidate link is reinforced when the
    distance between two neighbouring template pots matches the distance between their
    proposed partners. That is what lets it reject a locally-plausible but structurally
    wrong pairing.
    """
    import pygmtools as pygm

    n: int = len(template_pots_arr)
    m: int = len(transformed_pots)

    #*Build cost matrices from template and transformed, in order to obtain the
    #*distances between entries of both and each separately
    cross: np.ndarray = build_cost_matrix(template_pots_arr, transformed_pots)
    template_dist: np.ndarray = build_cost_matrix(template_pots_arr, template_pots_arr)
    target_dist: np.ndarray = build_cost_matrix(transformed_pots, transformed_pots)

    #*Mean spacing to the 4 nearest neighbours (5 taken since self is closest)
    neighbor_dist: float = (np.partition(template_dist, 5, axis=1)[:, :5].sum(axis=1) / 4).mean()
    template_neighbors: np.ndarray = template_dist < neighbor_dist

    #*Residuals are the C_{i, a} = |transformed_i - template_a| entries
    #*Take the median to make sure the spreads are scaled following the image's scale
    med_residual: float = np.median(cross.min(axis=1))
    sigma_u: float = sigma_u_mult * med_residual  #*spread of the residuals
    sigma_e: float = sigma_e_mult * med_residual  #*spread between two corresponding edges
    D_max: float = d_max_mult * neighbor_dist     #*no pot travels more than about one slot

    #*Affinity matrix built by pygmtools rather than by hand. Three things are easy to break
    #*here: pygmtools' flat index is a*n + i; `gaussian_aff_fn` divides by `sigma`, NOT
    #*sigma**2, so the squared spreads are what gets passed; and build_aff_mat knows nothing
    #*about candidate pairs, so the D_max node filter is applied afterwards.
    cand_mask: np.ndarray = cross <= D_max
    node_aff = lambda f1, f2: pygm.utils.gaussian_aff_fn(f1, f2, sigma=sigma_u ** 2) * cand_mask[None]
    edge_aff = lambda f1, f2: edge_w * pygm.utils.gaussian_aff_fn(f1, f2, sigma=sigma_e ** 2)

    #*The edge filters live in the connectivity: template edges only between neighbours,
    #*target edges only within D_max. Self-edges excluded (no edge in one of the graphs).
    conn1: np.ndarray = np.argwhere(template_neighbors & ~np.eye(n, dtype=bool))
    conn2: np.ndarray = np.argwhere((target_dist <= D_max) & ~np.eye(m, dtype=bool))
    edge_feat1: np.ndarray = template_dist[conn1[:, 0], conn1[:, 1]][:, None]
    edge_feat2: np.ndarray = target_dist[conn2[:, 0], conn2[:, 1]][:, None]

    #*n1/n2/ne1/ne2 MUST be passed. Left to infer, build_aff_mat derives the graph sizes from
    #*the largest index present in the connectivity arrays, so a pot with no edges at all --
    #*an outlier with no neighbour inside neighbor_dist, which ST-3 has -- silently sizes K
    #*one node short and the diagonal assignment then raises a shape mismatch.
    K: np.ndarray = pygm.utils.build_aff_mat(
        template_pots_arr[None], edge_feat1[None], conn1[None],
        transformed_pots[None], edge_feat2[None], conn2[None],
        n1=np.array([n]), ne1=np.array([len(conn1)]),
        n2=np.array([m]), ne2=np.array([len(conn2)]),
        node_aff_fn=node_aff, edge_aff_fn=edge_aff, backend='numpy',
    )[0]
    _cand_flat: np.ndarray = cand_mask.T.reshape(-1)
    K *= _cand_flat[:, None] * _cand_flat[None, :]

    S: np.ndarray = pygm.rrwm(K, n, m)    #*soft matrix

    #*To minimize it, use S, which is also rectangular, so min(n, m) pairs only are returned
    soft_row, soft_col = scipy.optimize.linear_sum_assignment(-S)

    matched: dict[int, int] = {}          #*template i -> target a
    for i, a in zip(soft_row, soft_col):  #*filter matches
        if cross[i, a] > D_max:
            continue
        if S[i, a] < s_floor:             #*only there to fill a slot
            continue
        matched[int(i)] = int(a)

    #*Format results as Hungarian: rows n..n+m-1 are dummies (new pot), cols m..m+n-1 are
    #*dummies (disappeared), so downstream code cannot tell the two assignments apart.
    taken: set[int] = set(matched.values())
    row_ind: list[int] = []
    col_ind: list[int] = []
    for i in range(n):
        row_ind.append(i)
        col_ind.append(matched.get(i, m + i))  #*unmatched template -> its own dummy column
    for a in range(m):
        if a not in taken:
            row_ind.append(n + a)              #*unclaimed target -> its own dummy row
            col_ind.append(a)
    return np.asarray(row_ind), np.asarray(col_ind)


#***Scoring***
def _score(template_pots: list, target_pots: list,
           row_ind: np.ndarray, col_ind: np.ndarray) -> dict:
    """Count tp / swap / miss / spurious against the slot_id ground truth.

    `correct` and `n_target` give node-assignment accuracy: the fraction of TARGET pots
    that ended up carrying the right identity, which is the quantity a growth series
    actually depends on.
    """
    n, m = len(template_pots), len(target_pots)
    tgt_slots: list = [p.slot_id for p in target_pots]
    tgt_set: set = {s for s in tgt_slots if s is not None}

    tp = swap = miss = spurious = correct = 0
    for i, j in zip(row_ind, col_ind):
        if i >= n:
            continue                      #*dummy row -> an unclaimed target, i.e. a "new pot"
        slot = template_pots[i].slot_id
        if slot is None:
            continue                      #*unlabelled template pot: no ground truth to score
        alive: bool = slot in tgt_set     #*does this pot still exist in the target?
        if j < m:                         #*a real link was made
            if tgt_slots[j] == slot:
                tp += 1
                correct += 1
            elif alive:
                swap += 1
            else:
                spurious += 1
        elif alive:                       #*sent to a dummy column although it was there
            miss += 1

    tpl_slots = [p.slot_id for p in template_pots]
    return {
        'tp': tp, 'swap': swap, 'miss': miss, 'spurious': spurious,
        'gt_links': sum(1 for s in tpl_slots if s is not None and s in tgt_set),
        'dropouts': sum(1 for s in tpl_slots if s is not None and s not in tgt_set),
        'correct': correct, 'n_target': m,
    }


def _f1(tp: int, swap: int, miss: int, spurious: int) -> float:
    """Pairwise identity-association F1 over links, NOT trajectory IDF1 (see `_idf1`).

    A swap costs twice: one wrong link made AND one right link missed. Note this is not the
    canonical detection F1 either -- pots come from the annotations, so nothing is ever
    "not detected"; every FP and FN here is an identity error.
    """
    fp, fn = swap + spurious, swap + miss
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else float('nan')


def _idf1(parser: dict, per_pair: list[dict]) -> dict:
    """Trajectory IDF1 (Ristani et al. 2016) by chaining the consecutive-date matchings.

    The pairwise `f1` scores each hop independently, so one swap costs one error out of
    thousands of links. That flatters the thing you actually care about, because an identity
    error COMPOUNDS: swap A3 and B7 between dates 3 and 4 and A3's series stays wrong for
    every later date. IDF1 charges all of it.

    Procedure, following the standard definition:

    1. Chain the gap-1 matchings into predicted tracks -- a target pot inherits its
       template's track id, and anything unclaimed starts a new track. This is the
       production path (consecutive dates), unlike the all-pairs direct protocol the
       gap curve uses.
    2. Ground-truth tracks are the `slot_id`s.
    3. Find the one-to-one predicted-track <-> gt-track mapping that maximises agreement
       (Hungarian on the contingency table), then count under that single global mapping.

    Because every pot belongs to exactly one gt track and exactly one predicted track --
    detection is given by the annotations, so there are no missed or hallucinated pots --
    IDFP and IDFN are equal here and IDF1 reduces to IDTP / n_detections: the fraction of
    pot-observations carrying the right identity once tracks are matched end to end.
    """
    by_terrace: dict[str, list[dict]] = {}
    for p in per_pair:
        if p['gap'] == 1:
            by_terrace.setdefault(p['terrace'], []).append(p)

    idtp_tot = n_gt_tot = n_pred_tot = 0
    rows: list[dict] = []
    for terrace, links in sorted(by_terrace.items()):
        links.sort(key=lambda p: p['date_a'])
        keys: list[str] = sorted(parser[terrace].keys(), key=lambda nm: int(nm.split("-", 1)[0]))

        #*track_of[(date_index, pot_index)] -> predicted track id
        track_of: dict[tuple[int, int], int] = {}
        next_id: int = 0
        first: int = links[0]['date_a']
        for j in range(len(parser[terrace][keys[first]]['pots'])):
            track_of[(first, j)] = next_id
            next_id += 1

        for p in links:
            a, b = p['date_a'], p['date_b']
            n = len(parser[terrace][keys[a]]['pots'])
            m = len(parser[terrace][keys[b]]['pots'])
            for i, j in zip(p['row_ind'], p['col_ind']):
                if j >= m:
                    continue                      #*template -> dummy: the track ends here
                if i < n and (a, i) in track_of:
                    track_of[(b, j)] = track_of[(a, i)]   #*inherit the identity
                else:
                    track_of[(b, j)] = next_id            #*dummy row, i.e. a new pot
                    next_id += 1
            for j in range(m):                    #*anything the chain never reached
                track_of.setdefault((b, j), next_id)
                if track_of[(b, j)] == next_id:
                    next_id += 1

        #*Contingency table: predicted track id x slot_id, counted over pot-observations.
        counts: dict[tuple[int, str], int] = {}
        slots: dict[str, int] = {}
        tracks: dict[int, int] = {}
        for (d, j), tid in track_of.items():
            slot = parser[terrace][keys[d]]['pots'][j].slot_id
            if slot is None:
                continue
            slots.setdefault(slot, len(slots))
            tracks.setdefault(tid, len(tracks))
            counts[(tid, slot)] = counts.get((tid, slot), 0) + 1

        if not counts:
            continue
        table = np.zeros((len(tracks), len(slots)))
        for (tid, slot), c in counts.items():
            table[tracks[tid], slots[slot]] = c
        r_i, c_i = scipy.optimize.linear_sum_assignment(-table)   #*maximise agreement
        idtp: int = int(table[r_i, c_i].sum())
        n_det: int = int(table.sum())

        idtp_tot += idtp
        n_gt_tot += n_det
        n_pred_tot += n_det
        rows.append({'terrace': terrace, 'idf1': 2 * idtp / (2 * idtp + 2 * (n_det - idtp)),
                     'idtp': idtp, 'n_detections': n_det, 'n_tracks': len(tracks),
                     'n_slots': len(slots)})

    idfp: int = n_pred_tot - idtp_tot
    idfn: int = n_gt_tot - idtp_tot
    denom: int = 2 * idtp_tot + idfp + idfn
    return {'idf1': float(2 * idtp_tot / denom) if denom else float('nan'),
            'idtp': idtp_tot, 'idfp': idfp, 'idfn': idfn,
            'n_detections': n_gt_tot, 'idf1_by_terrace': rows}


def _residual_slots(template_pots: list, target_pots: list,
                    template_pots_arr: np.ndarray, transformed_pots: np.ndarray,
                    nn: float) -> float:
    """Median distance from each template pot to its TRUE counterpart, in slot units.

    Uses the ground truth, so it measures alignment quality without being confounded by
    whichever assignment ran. Past ~0.3 slots a pot is closer to its neighbour's position
    than its own and the matcher starts guessing regardless of how good it is.
    """
    idx: dict = {p.slot_id: j for j, p in enumerate(target_pots) if p.slot_id is not None}
    d: list[float] = [
        float(np.linalg.norm(template_pots_arr[i] - transformed_pots[idx[p.slot_id]]) / nn)
        for i, p in enumerate(template_pots) if p.slot_id in idx
    ]
    return float(np.median(d)) if d else float('nan')


#***Methods to call (API)***
def track(template_pots: list, target_pots: list,
          template_points: list | None = None, target_points: list | None = None,
          alignment: str = 'cpd', assignment: str = 'hungarian', *,
          p_val_mult: float = P_VAL_MULT, cpd_w: float = CPD_W, **rrwm_params) -> dict:
    """Match one image pair with the chosen alignment + assignment. Returns a plain dict.

    `row_ind`/`col_ind` use the padded convention documented at module level, identically
    for both assignments, so a caller (or the notebook's visualization cell) needs no
    knowledge of which one ran. Returns ``None`` for `row_ind` when the alignment could not
    be computed -- 'affine' needs 3 reference points shared by the two images.
    """
    if alignment not in ALIGNMENTS:
        raise ValueError(f"alignment must be one of {ALIGNMENTS}, got {alignment!r}")
    if assignment not in ASSIGNMENTS:
        raise ValueError(f"assignment must be one of {ASSIGNMENTS}, got {assignment!r}")

    template_pots_arr: np.ndarray = np.asarray(
        [[p.x_center_abs, p.y_center_abs] for p in template_pots], dtype=float)
    target_pots_arr: np.ndarray = np.asarray(
        [[p.x_center_abs, p.y_center_abs] for p in target_pots], dtype=float)

    t0: float = time.perf_counter()
    if alignment == 'affine':
        transformed_pots, align_info = _align_affine(template_points, target_points, target_pots_arr)
    else:
        transformed_pots, align_info = _align_cpd(template_pots_arr, target_pots_arr, cpd_w)
    align_s: float = time.perf_counter() - t0

    if transformed_pots is None:
        return {'row_ind': None, 'col_ind': None, 'transformed': None,
                'align_info': None, 'align_s': align_s, 'assign_s': 0.0,
                'alignment': alignment, 'assignment': assignment}

    nn: float = median_nn(template_pots_arr)

    t1: float = time.perf_counter()
    if assignment == 'hungarian':
        row_ind, col_ind = _assign_hungarian(template_pots_arr, transformed_pots, p_val_mult * nn)
    else:
        row_ind, col_ind = _assign_rrwm(template_pots_arr, transformed_pots, **rrwm_params)
    assign_s: float = time.perf_counter() - t1

    out: dict = {
        'row_ind': row_ind, 'col_ind': col_ind, 'transformed': transformed_pots,
        'align_info': align_info, 'align_s': align_s, 'assign_s': assign_s,
        'alignment': alignment, 'assignment': assignment, 'nn': nn,
        #*Label-free residual estimate: what a production QC gate would use, since it needs
        #*no slot_id. Biased low against the true-match residual but monotone with it.
        'residual_proxy': float(np.median(
            build_cost_matrix(template_pots_arr, transformed_pots).min(axis=1)) / nn),
    }
    out.update(_score(template_pots, target_pots, row_ind, col_ind))
    out['f1'] = _f1(out['tp'], out['swap'], out['miss'], out['spurious'])
    out['residual_slots'] = _residual_slots(
        template_pots, target_pots, template_pots_arr, transformed_pots, nn)

    #*Same three rates and denominators `evaluate` pools, so one pair can be read without
    #*doing the arithmetic by hand. Treat them as diagnostics only: a single pair has tiny
    #*denominators -- ST-2 d0->d3 has 2 dropouts, so its spurious_rate can only be 0, 0.5 or
    #*1 -- so quote the pooled figures from `evaluate` and use these to inspect one pair.
    out['accuracy'] = out['correct'] / out['n_target'] if out['n_target'] else float('nan')
    out['swap_rate'] = out['swap'] / out['gt_links'] if out['gt_links'] else float('nan')
    out['miss_rate'] = out['miss'] / out['gt_links'] if out['gt_links'] else float('nan')
    out['spurious_rate'] = out['spurious'] / out['dropouts'] if out['dropouts'] else float('nan')
    return out


def evaluate(parser: dict, alignment: str = 'cpd', assignment: str = 'hungarian', *,
             p_val_mult: float = P_VAL_MULT, cpd_w: float = CPD_W,
             verbose: bool = True, **rrwm_params) -> dict:
    """Run one combination over every labelled date pair and pool the metrics.

    Pairs are **all-pairs and direct**: (0, 2) matches date 0 to date 2 with date 1 skipped
    and never chained, because the question F1-vs-gap answers is "what if this date is
    missing", and then there is nothing to chain through.

    Terraces with no `bed_position` labels at all are skipped and counted -- ST-6 is in that
    state, and a silent exclusion is how you end up reporting on 6 terraces while believing
    it was 7.
    """
    per_pair: list[dict] = []
    skipped_unlabelled = skipped_alignment = 0

    for terrace in parser:
        keys: list[str] = sorted(parser[terrace].keys(), key=lambda nm: int(nm.split("-", 1)[0]))
        for a, b in itertools.combinations(range(len(keys)), 2):
            tpl_pots = parser[terrace][keys[a]]['pots']
            tgt_pots = parser[terrace][keys[b]]['pots']
            if len(tpl_pots) < 3 or len(tgt_pots) < 3:
                continue
            if not any(p.slot_id for p in tpl_pots) or not any(p.slot_id for p in tgt_pots):
                skipped_unlabelled += 1
                continue
            res: dict = track(
                tpl_pots, tgt_pots,
                parser[terrace][keys[a]]['points'], parser[terrace][keys[b]]['points'],
                alignment=alignment, assignment=assignment,
                p_val_mult=p_val_mult, cpd_w=cpd_w, **rrwm_params)
            if res['row_ind'] is None:
                skipped_alignment += 1
                continue
            res['terrace'] = terrace
            res['gap'] = b - a
            res['date_a'], res['date_b'] = a, b   #*needed to chain gap-1 pairs into trajectories
            #*Label Studio propagates annotations forward, so pairing index j with index j
            #*already scores something. Any F1 at or under this proves nothing.
            k: int = min(len(tpl_pots), len(tgt_pots))
            res['identity_correct'] = sum(
                1 for x in range(k)
                if tpl_pots[x].slot_id and tpl_pots[x].slot_id == tgt_pots[x].slot_id)
            res['identity_n'] = k
            per_pair.append(res)

    if not per_pair:
        raise ValueError(f"no usable pairs for {alignment!r} + {assignment!r}")

    def _tot(key: str) -> int:
        return int(sum(p[key] for p in per_pair))

    tp, swap, miss, spurious = _tot('tp'), _tot('swap'), _tot('miss'), _tot('spurious')
    gt_links, dropouts = _tot('gt_links'), _tot('dropouts')
    predicted: int = tp + swap + spurious     #*links actually made

    def _rate_std(num_key: str, den_key: str) -> float:
        """Spread of the per-pair rate across image pairs. NOT a standard error."""
        vals = [p[num_key] / p[den_key] for p in per_pair if p[den_key]]
        return float(np.std(vals)) if len(vals) > 1 else float('nan')

    by_gap: dict[int, list[dict]] = {}
    for p in per_pair:
        by_gap.setdefault(p['gap'], []).append(p)
    f1_by_gap: list[dict] = [
        {'gap': g,
         'f1': _f1(sum(q['tp'] for q in rows), sum(q['swap'] for q in rows),
                   sum(q['miss'] for q in rows), sum(q['spurious'] for q in rows)),
         'n_pairs': len(rows),
         'n_links': int(sum(q['gt_links'] for q in rows))}
        for g, rows in sorted(by_gap.items())
    ]

    by_terr: dict[str, list[dict]] = {}
    for p in per_pair:
        by_terr.setdefault(p['terrace'], []).append(p)
    by_terrace: list[dict] = [
        {'terrace': t,
         'f1': _f1(sum(q['tp'] for q in rows), sum(q['swap'] for q in rows),
                   sum(q['miss'] for q in rows), sum(q['spurious'] for q in rows)),
         'residual_slots': float(np.median([q['residual_slots'] for q in rows])),
         'tp': int(sum(q['tp'] for q in rows)), 'swap': int(sum(q['swap'] for q in rows)),
         'miss': int(sum(q['miss'] for q in rows)),
         'spurious': int(sum(q['spurious'] for q in rows)),
         'n_pairs': len(rows)}
        for t, rows in sorted(by_terr.items())
    ]

    #*Trajectory IDF1, from chaining the consecutive matchings. Reuses the gap-1 results
    #*already computed above rather than re-running them.
    traj: dict = _idf1(parser, per_pair)

    report: dict = {
        'alignment': alignment, 'assignment': assignment,
        'p_val_mult': p_val_mult, 'cpd_w': cpd_w,

        #*Pairwise identity-association F1: scores each hop independently.
        'f1': _f1(tp, swap, miss, spurious),
        'f1_std': float(np.std([p['f1'] for p in per_pair])),
        'f1_by_gap': f1_by_gap,
        #*Trajectory IDF1: identity carried end to end, so errors compound. Expect it below
        #*`f1` -- the gap between the two is the cost of compounding.
        'idf1': traj['idf1'],
        'idtp': traj['idtp'], 'idfp': traj['idfp'], 'idfn': traj['idfn'],
        'idf1_n_detections': traj['n_detections'],
        'idf1_by_terrace': traj['idf1_by_terrace'],

        'swap_rate': swap / gt_links if gt_links else float('nan'),
        'swap_rate_std': _rate_std('swap', 'gt_links'),
        'miss_rate': miss / gt_links if gt_links else float('nan'),
        'miss_rate_std': _rate_std('miss', 'gt_links'),
        #*Denominator is dropouts, not gt_links: a spurious link is only possible where the
        #*pot had actually died.
        'spurious_rate': spurious / dropouts if dropouts else float('nan'),
        'spurious_rate_std': _rate_std('spurious', 'dropouts'),
        #*Precision-flavoured denominator: of the links the matcher volunteered, how many
        #*were wrong. Immune to gaming by simply refusing to link.
        'swap_rate_of_predicted': swap / predicted if predicted else float('nan'),

        'accuracy': _tot('correct') / _tot('n_target'),
        'tp': tp, 'swap': swap, 'miss': miss, 'spurious': spurious,
        'gt_links': gt_links, 'dropouts': dropouts, 'predicted': predicted,
        'n_pairs': len(per_pair),
        'skipped_unlabelled': skipped_unlabelled, 'skipped_alignment': skipped_alignment,

        'residual_slots': float(np.median([p['residual_slots'] for p in per_pair])),
        'residual_slots_std': float(np.std([p['residual_slots'] for p in per_pair])),
        'residual_proxy': float(np.median([p['residual_proxy'] for p in per_pair])),

        'align_ms': float(np.median([p['align_s'] for p in per_pair]) * 1e3),
        'assign_ms': float(np.median([p['assign_s'] for p in per_pair]) * 1e3),

        'identity_baseline': _tot('identity_correct') / _tot('identity_n'),
        'by_terrace': by_terrace,
        'per_pair': per_pair,
    }
    if verbose:
        summarize(report)
    return report


def summarize(report: dict) -> None:
    """Print the report as fixed-width tables, in the style of optimize_ellipse_rcnn."""
    r = report
    print(f"\n=== {r['alignment']} + {r['assignment']}  "
          f"(p_val={r['p_val_mult']:.2f}x NN, cpd_w={r['cpd_w']:.2f}) ===")
    print(f"  f1 {r['f1']:.4f} (std {r['f1_std']:.4f})   accuracy {r['accuracy']:.4f}"
          f"   identity baseline {r['identity_baseline']:.4f}")
    #*Trajectory IDF1 sits below the pairwise f1 by however much identity errors compound.
    print(f"  IDF1 {r['idf1']:.4f} (trajectory, chained consecutive dates)"
          f"   idtp {r['idtp']}/{r['idf1_n_detections']}  idfp {r['idfp']}  idfn {r['idfn']}")
    print(f"  swap {r['swap_rate']:.4f} (std {r['swap_rate_std']:.4f}) /{r['gt_links']} links"
          f"   [of predicted {r['swap_rate_of_predicted']:.4f}]")
    print(f"  miss {r['miss_rate']:.4f} (std {r['miss_rate_std']:.4f}) /{r['gt_links']} links")
    print(f"  spurious {r['spurious_rate']:.4f} (std {r['spurious_rate_std']:.4f})"
          f" /{r['dropouts']} dropouts")
    print(f"  residual {r['residual_slots']:.3f} slots (proxy {r['residual_proxy']:.3f})"
          f"   align {r['align_ms']:.2f} ms   assign {r['assign_ms']:.3f} ms")
    print(f"  {r['n_pairs']} pairs"
          + (f", {r['skipped_unlabelled']} skipped (unlabelled)" if r['skipped_unlabelled'] else "")
          + (f", {r['skipped_alignment']} skipped (no alignment)" if r['skipped_alignment'] else ""))

    print(f"\n    {'gap':>4}{'f1':>9}{'n_pairs':>9}{'n_links':>9}")
    for row in r['f1_by_gap']:
        print(f"    {row['gap']:>4}{row['f1']:>9.4f}{row['n_pairs']:>9}{row['n_links']:>9}")

    idf1_of: dict = {row['terrace']: row for row in r['idf1_by_terrace']}
    print(f"\n    {'terrace':>9}{'f1':>9}{'idf1':>9}{'resid':>8}{'tp/swap/miss/spur':>20}{'n_pairs':>9}")
    for row in r['by_terrace']:
        tag = f"{row['tp']}/{row['swap']}/{row['miss']}/{row['spurious']}"
        idf1 = idf1_of.get(row['terrace'], {}).get('idf1', float('nan'))
        print(f"    {row['terrace']:>9}{row['f1']:>9.4f}{idf1:>9.4f}{row['residual_slots']:>8.3f}"
              f"{tag:>20}{row['n_pairs']:>9}")

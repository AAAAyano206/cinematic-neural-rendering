"""Estimate a 2-D similarity transform from a source view to its photo-style target.

The function ``estimate(source, target, box)`` maps a source vehicle box
(800x600 BGR uint8) onto the same vehicle in the generated measuring reference.
Only the box interior is used for fitting; the surrounding background is never
part of the data term.  A coarse template translation absorbs the large global
offset seen in the dark-street reference, then a four-parameter similarity ECC
(reflection-free: uniform scale, rotation, translation) is refined.  Corner
optical flow is measured as an independent consistency check.  If the refined
model is degenerate or does not improve the masked correlation, the estimator
falls back to a projected affine fit, the coarse translation, or identity.
"""
import cv2 as cv
import numpy as np

_MARGIN = 6
_COARSE_MIN_MARGIN = 24
_COARSE_MAX_MARGIN = 80
_MIN_BOX = 12
_MAX_ECC_ITER = 140


def _clip_box(box, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1 = min(max(0, x1), w - 1)
    y1 = min(max(0, y1), h - 1)
    x2 = min(max(x1 + 1, x2), w)
    y2 = min(max(y1 + 1, y2), h)
    return x1, y1, x2, y2


def _gray_stage(source, target):
    if source is None or target is None:
        raise ValueError("source and target must be BGR images")
    if source.ndim != 3 or target.ndim != 3 or source.shape[2] < 3 or target.shape[2] < 3:
        raise ValueError("source and target must be 3-channel BGR images")
    if source.shape[:2] != target.shape[:2]:
        raise ValueError("source and target must share the same size")
    sg = cv.cvtColor(source[:, :, :3], cv.COLOR_BGR2GRAY).astype(np.float32)
    tg = cv.cvtColor(target[:, :, :3], cv.COLOR_BGR2GRAY).astype(np.float32)
    return sg, tg


def _coarse_translation(sg, tg, box):
    """Find the target translation of the source box with normalized template matching."""
    h, w = sg.shape
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad = int(round(0.28 * max(bw, bh)))
    pad = max(_COARSE_MIN_MARGIN, min(_COARSE_MAX_MARGIN, pad))
    pad = min(pad, x1, y1, w - x2, h - y2)
    if pad < 0:
        pad = 0
    window = tg[y1 - pad:y2 + pad, x1 - pad:x2 + pad]
    template = sg[y1:y2, x1:x2]
    if template.shape[0] < 2 or template.shape[1] < 2:
        return 0.0, 0.0, 0.0
    if window.shape[0] < template.shape[0] or window.shape[1] < template.shape[1]:
        return 0.0, 0.0, 0.0
    try:
        resp = cv.matchTemplate(window, template, cv.TM_CCOEFF_NORMED)
        _, peak, _, loc = cv.minMaxLoc(resp)
        return float(loc[0] - pad), float(loc[1] - pad), float(peak)
    except cv.error:
        return 0.0, 0.0, 0.0


def _evaluate_similarity(tg, sg, mask, M):
    """Masked correlation and intensity-residual error of a source->target map."""
    h, w = sg.shape
    if not np.all(np.isfinite(M)):
        return -1.0, float("inf"), float("inf")
    flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    warped = cv.warpAffine(tg, M.astype(np.float32), (w, h),
                           flags=flags,
                           borderMode=cv.BORDER_CONSTANT, borderValue=0)
    coverage = cv.warpAffine(np.ones((h, w), np.float32), M.astype(np.float32), (w, h),
                             flags=flags,
                             borderMode=cv.BORDER_CONSTANT, borderValue=0)
    valid = (mask > 0) & (coverage > 0.995)
    n = int(valid.sum())
    if n < 32:
        return -1.0, float("inf"), float("inf")
    a = sg[valid].astype(np.float64)
    b = warped[valid].astype(np.float64)
    if a.std() < 1e-6 or b.std() < 1e-6:
        return -1.0, float("inf"), float("inf")
    corr = float(np.corrcoef(a, b)[0, 1])
    # One global linear exposure term is allowed before measuring residual.
    A = np.stack([b, np.ones_like(b)], axis=1)
    coef, *_ = np.linalg.lstsq(A, a, rcond=None)
    resid = a - A @ coef
    return corr, float(np.mean(np.abs(resid))), float(np.mean(np.abs(a - b)))


def _edge_support(source_gray, target_gray, mask, M=None, max_dist=2):
    """Fraction of source edges close to a target edge (and vice versa)."""
    h, w = source_gray.shape
    es = cv.Canny(np.clip(source_gray, 0, 255).astype(np.uint8), 40, 120)
    if M is None:
        et = cv.Canny(np.clip(target_gray, 0, 255).astype(np.uint8), 40, 120)
    else:
        et = cv.Canny(cv.warpAffine(target_gray, M.astype(np.float32), (w, h),
                                    flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP,
                                    borderMode=cv.BORDER_CONSTANT, borderValue=0)
                      .clip(0, 255).astype(np.uint8), 40, 120)
    valid = mask > 0
    es = ((es > 0) & valid)
    et = ((et > 0) & valid)
    if es.sum() < 16 or et.sum() < 16:
        return 0.0
    dt_t = cv.distanceTransform((~(et > 0)).astype(np.uint8) * 255, cv.DIST_L2, 3)
    dt_s = cv.distanceTransform((~(es > 0)).astype(np.uint8) * 255, cv.DIST_L2, 3)
    a = float((dt_t[es] <= max_dist).mean())
    b = float((dt_s[et] <= max_dist).mean())
    return 0.5 * (a + b)


def _similarity_ecc(tg, sg, gx, gy, box, q, max_iter=_MAX_ECC_ITER):
    """Maximize masked normalized correlation over four similarity parameters.

    ``q = (a, b, tx, ty)`` maps target coordinates to source coordinates:
    x_s = a*x_t - b*y_t + tx,  y_s = b*x_t + a*y_t + ty.
    The returned q is the inverse of the desired source->target similarity.
    """
    h, w = sg.shape
    x1, y1, x2, y2 = box
    rx1, ry1 = max(0, x1 - _MARGIN), max(0, y1 - _MARGIN)
    rx2, ry2 = min(w, x2 + _MARGIN), min(h, y2 + _MARGIN)
    yy, xx = np.mgrid[ry1:ry2, rx1:rx2]
    xx = xx.astype(np.float64)
    yy = yy.astype(np.float64)
    T0 = tg[ry1:ry2, rx1:rx2].astype(np.float64)
    mask0 = np.zeros(T0.shape, np.uint8)
    mask0[max(0, y1 - ry1):max(0, y2 - ry1),
          max(0, x1 - rx1):max(0, x2 - rx1)] = 1

    a, b, tx, ty = [float(v) for v in q]
    lam = 1e-3
    rho = None
    converged = False
    iters = 0
    for it in range(max_iter):
        iters = it + 1
        mx = (a * xx - b * yy + tx).astype(np.float32)
        my = (b * xx + a * yy + ty).astype(np.float32)
        inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
        Iw = cv.remap(sg, mx, my, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT,
                      borderValue=0).astype(np.float64)
        GX = cv.remap(gx, mx, my, cv.INTER_LINEAR).astype(np.float64)
        GY = cv.remap(gy, mx, my, cv.INTER_LINEAR).astype(np.float64)
        ok = inside & (mask0 > 0)
        if int(ok.sum()) < 64:
            break
        t = T0[ok]
        iw = Iw[ok]
        gxs = GX[ok]
        gys = GY[ok]
        X = xx[ok]
        Y = yy[ok]
        t = t - t.mean()
        iw = iw - iw.mean()
        nt = float(np.sqrt((t * t).sum())) + 1e-12
        ni = float(np.sqrt((iw * iw).sum())) + 1e-12
        tn = t / nt
        un = iw / ni
        r = float(tn @ un)
        if rho is None:
            rho = r
        if not np.isfinite(r):
            break
        J = np.stack([gxs * X + gys * Y, -gxs * Y + gys * X, gxs, gys], axis=1)
        Jm = J - J.mean(axis=0)
        g = (tn @ Jm) / ni - r * (un @ Jm) / ni
        Jp = Jm - un[:, None] * (un @ Jm)[None, :] / ni
        H = (Jp.T @ Jp) / (ni * ni)
        if not np.all(np.isfinite(H)) or not np.all(np.isfinite(g)):
            break
        try:
            d = np.linalg.solve(H + lam * np.diag(np.maximum(np.diag(H), 1e-12)), g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(d)):
            break
        nstep = float(np.hypot(d[2], d[3]))
        max_geo = max(abs(d[0]), abs(d[1]))
        if nstep > 3.0 or max_geo > 0.05:
            fac = min(3.0 / max(nstep, 1e-12), 0.05 / max(max_geo, 1e-12))
            d = d * fac
        na, nb, ntx, nty = a + d[0], b + d[1], tx + d[2], ty + d[3]
        nxx = (na * xx - nb * yy + ntx).astype(np.float32)
        nyy = (nb * xx + na * yy + nty).astype(np.float32)
        ok2 = (nxx >= 0) & (nxx <= w - 1) & (nyy >= 0) & (nyy <= h - 1) & (mask0 > 0)
        if int(ok2.sum()) > 64:
            I2 = cv.remap(sg, nxx, nyy, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT,
                          borderValue=0).astype(np.float64)[ok2]
            t2 = T0[ok2]
            t2 = t2 - t2.mean()
            I2 = I2 - I2.mean()
            r2 = float((t2 @ I2) / (np.sqrt((t2 * t2).sum()) * np.sqrt((I2 * I2).sum()) + 1e-12))
        else:
            r2 = -2.0
        if r2 > r:
            a, b, tx, ty = na, nb, ntx, nty
            rho = r2
            lam = max(lam / 3.0, 1e-7)
            if nstep < 0.02 and abs(r2 - r) < 1e-5:
                converged = True
                break
        else:
            lam = min(lam * 8.0, 1e6)
            if lam > 1e5:
                converged = True
                break
    return np.array([a, b, tx, ty], dtype=np.float64), float(rho if rho is not None else -1.0), iters, converged


def _q_to_matrix(q):
    """Convert the target->source similarity q into the source->target 2x3 map."""
    a, b, tx, ty = [float(v) for v in q]
    den = a * a + b * b
    if not np.isfinite(den) or den < 1e-9:
        return None, None
    # inverse of [[a,-b],[b,a]] is [[a,b],[-b,a]] / den
    ai = a / den
    bi = b / den
    A = np.array([[ai, bi], [-bi, ai]], dtype=np.float64)
    t = -(A @ np.array([tx, ty], dtype=np.float64))
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = A
    M[:, 2] = t
    s = float(np.sqrt(ai * ai + bi * bi))
    ang = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    return M, (s, ang)


def _center_shift(M, box):
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    p = M @ np.array([cx, cy, 1.0])
    return float(p[0] - cx), float(p[1] - cy)


def _similarity_from_affine(affine_ts, box):
    """Project an affine target->source warp to the nearest similarity map."""
    A = affine_ts[:, :2].astype(np.float64)
    b = affine_ts[:, 2].astype(np.float64)
    try:
        Ainv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return None
    U, S, Vt = np.linalg.svd(Ainv)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        # Reflection is not part of the model; flip the weakest singular vector.
        U[:, -1] *= -1
        R = U @ Vt
    s = float(np.sqrt(abs(np.linalg.det(Ainv))))
    c = np.array([(box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5], dtype=np.float64)
    c2 = Ainv @ c + (-Ainv @ b)
    A2 = s * R
    t2 = c2 - A2 @ c
    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = A2
    M[:, 2] = t2
    return M


def _affine_candidate(sg, tg, box, q0):
    x1, y1, x2, y2 = box
    h, w = sg.shape
    mask = np.zeros((h, w), np.uint8)
    mask[y1:y2, x1:x2] = 255
    warp = np.array([[q0[0], -q0[1], q0[2]],
                     [q0[1], q0[0], q0[3]]], dtype=np.float32)
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 160, 1e-4)
    try:
        _, Maf = cv.findTransformECC(tg, sg, warp, cv.MOTION_AFFINE, criteria, mask, 5)
    except cv.error:
        return None
    if not np.all(np.isfinite(Maf)):
        return None
    return _similarity_from_affine(Maf, box)


def _flow_check(sg, tg, box, M):
    """Track stable source corners and measure agreement with the fitted map."""
    h, w = sg.shape
    x1, y1, x2, y2 = box
    mask = np.zeros((h, w), np.uint8)
    mask[y1:y2, x1:x2] = 255
    pts = cv.goodFeaturesToTrack(sg.astype(np.uint8), 300, 0.01, 6, mask=mask, blockSize=5)
    out = {"flow_tracks": 0, "flow_inliers": 0, "flow_inlier_ratio": 0.0,
           "flow_median_residual_px": None, "flow_refit": None}
    if pts is None or len(pts) < 4:
        return out
    p0 = pts.reshape(-1, 2).astype(np.float32)
    pred = p0 @ M[:, :2].T + M[:, 2]
    inside = (pred[:, 0] > 2) & (pred[:, 0] < w - 3) & (pred[:, 1] > 2) & (pred[:, 1] < h - 3)
    p0 = p0[inside]
    pred = pred[inside].astype(np.float32)
    if len(p0) < 4:
        return out
    crit = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 0.01)
    sg8 = np.clip(sg, 0, 255).astype(np.uint8)
    tg8 = np.clip(tg, 0, 255).astype(np.uint8)
    fwd, st, _ = cv.calcOpticalFlowPyrLK(sg8, tg8, p0, pred.copy(), winSize=(21, 21),
                                         maxLevel=3, criteria=crit,
                                         flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    back, bst, _ = cv.calcOpticalFlowPyrLK(tg8, sg8, fwd, p0.copy(), winSize=(21, 21),
                                           maxLevel=3, criteria=crit,
                                           flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    fb = np.linalg.norm(back.reshape(-1, 2) - p0, axis=1)
    ok = (st.ravel() == 1) & (bst.ravel() == 1) & (fb < 1.0)
    if int(ok.sum()) < 4:
        return out
    a = p0[ok]
    b = fwd.reshape(-1, 2)[ok]
    resid = np.linalg.norm(b - (a @ M[:, :2].T + M[:, 2]), axis=1)
    out["flow_tracks"] = int(len(a))
    out["flow_inliers"] = int((resid < 1.5).sum())
    out["flow_inlier_ratio"] = float(out["flow_inliers"] / max(1, len(a)))
    out["flow_median_residual_px"] = float(np.median(resid))
    if len(a) >= 8:
        try:
            R, inl = cv.estimateAffinePartial2D(a, b, method=cv.RANSAC,
                                                ransacReprojThreshold=1.5,
                                                maxIters=2000, confidence=0.99)
        except cv.error:
            R = None
        if R is not None and np.all(np.isfinite(R)) and inl is not None and int(inl.sum()) >= 6:
            s = float(np.hypot(R[0, 0], R[1, 0]))
            ang = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
            cs = _center_shift(R, box)
            out["flow_refit"] = {"scale": s, "rotation_deg": ang,
                                 "center_shift": [cs[0], cs[1]],
                                 "inliers": int(inl.sum())}
    return out


def _matrix_entry(method, M, box, mask, sg, tg):
    corr, mae, raw_mae = _evaluate_similarity(tg, sg, mask, M)
    s = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    ang = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    cs = _center_shift(M, box)
    plausible = bool(np.all(np.isfinite(M)) and 0.88 <= s <= 1.12 and abs(ang) <= 6.0)
    return {"method": method, "matrix": M, "corr": corr, "mae": mae,
            "raw_mae": raw_mae, "scale": s, "rotation_deg": ang,
            "center_shift": [cs[0], cs[1]], "plausible": plausible}


def estimate(source, target, box):
    """Return ``(matrix, stats)`` for the source->target vehicle similarity.

    Parameters
    ----------
    source, target : np.ndarray
        Two 600x800 BGR uint8 images (any identical HxW pair is accepted).
    box : sequence of 4 numbers
        Vehicle bounding box ``[x1, y1, x2, y2]`` in source coordinates.

    Returns
    -------
    matrix : np.float32 ndarray, shape (2, 3)
        Similarity map p_target = A p_source + t (uniform scale + rotation).
    stats : dict
        Plain Python scalars/lists; JSON-serialisable diagnostics and error
        measurements.  ``stats['fallback']`` is None for the primary model.
    """
    source = np.asarray(source)
    target = np.asarray(target)
    sg, tg = _gray_stage(source, target)
    h, w = sg.shape
    x1, y1, x2, y2 = _clip_box(box, sg.shape)
    bw, bh = x2 - x1, y2 - y1
    mask = np.zeros((h, w), np.uint8)
    mask[y1:y2, x1:x2] = 255
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    stats = {"version": 1, "ok": False, "method": "identity", "fallback": "invalid_box",
             "scale": 1.0, "rotation_deg": 0.0,
             "translation": [0.0, 0.0], "center_shift": [0.0, 0.0],
             "box": [x1, y1, x2, y2]}

    if bw < _MIN_BOX or bh < _MIN_BOX:
        return identity.astype(np.float32), stats

    before_corr, before_mae, before_raw = _evaluate_similarity(tg, sg, mask, identity)
    before_edge = _edge_support(sg, tg, mask, None)
    dx, dy, peak = _coarse_translation(sg, tg, (x1, y1, x2, y2))

    entries = []
    ident = _matrix_entry("identity", identity, (x1, y1, x2, y2), mask, sg, tg)
    ident["corr"] = before_corr
    ident["mae"] = before_mae
    ident["raw_mae"] = before_raw
    entries.append(ident)

    trans = identity.copy()
    trans[0, 2], trans[1, 2] = dx, dy
    entries.append(_matrix_entry("template_translation", trans, (x1, y1, x2, y2), mask, sg, tg))

    # Similarity refinement, initialised by the coarse translation.
    gx = cv.Sobel(sg, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(sg, cv.CV_32F, 0, 1, ksize=3)
    q0 = (1.0, 0.0, -dx, -dy)
    q, rho, iters, converged = _similarity_ecc(tg, sg, gx, gy, (x1, y1, x2, y2), q0)
    Msim, simp = _q_to_matrix(q)
    sim_entry = None
    if Msim is not None:
        sim_entry = _matrix_entry("similarity_ecc", Msim, (x1, y1, x2, y2), mask, sg, tg)
        sim_entry["ecc_rho"] = float(rho)
        sim_entry["ecc_iterations"] = int(iters)
        sim_entry["ecc_converged"] = bool(converged)
        entries.append(sim_entry)
    else:
        sim_entry = {"method": "similarity_ecc", "matrix": identity.copy(), "corr": -1.0,
                     "mae": float("inf"), "raw_mae": float("inf"), "scale": 1.0,
                     "rotation_deg": 0.0, "center_shift": [0.0, 0.0], "plausible": False,
                     "ecc_rho": float(rho), "ecc_iterations": int(iters),
                     "ecc_converged": bool(converged)}

    # Only spend time on the affine fallback when the similarity fit is weak.
    best_corr = max(e["corr"] for e in entries)
    if (sim_entry.get("corr", -1.0) < before_corr + 0.01) or not sim_entry.get("plausible", False):
        Maf = _affine_candidate(sg, tg, (x1, y1, x2, y2), q0)
        if Maf is not None:
            entries.append(_matrix_entry("affine_projection", Maf, (x1, y1, x2, y2), mask, sg, tg))

    # Pick the plausible candidate with the highest masked correlation.  Ties
    # prefer the primary similarity model.
    prefer = {"similarity_ecc": 3, "affine_projection": 2,
              "template_translation": 1, "identity": 0}
    usable = [e for e in entries if e.get("plausible", False) and np.isfinite(e["corr"])]
    if not usable:
        usable = [e for e in entries if e["method"] in ("template_translation", "identity")]
    usable.sort(key=lambda e: (round(e["corr"], 6), prefer.get(e["method"], -1)), reverse=True)
    best = usable[0]
    M = best["matrix"].astype(np.float64)
    chosen = best["method"]
    fallback = None
    if chosen != "similarity_ecc":
        fallback = chosen if chosen != "identity" else "identity"
        if chosen == "template_translation":
            fallback = "translation_only"

    after_corr, after_mae, after_raw = _evaluate_similarity(tg, sg, mask, M)
    after_edge = _edge_support(sg, tg, mask, M)
    flow = _flow_check(sg, tg, (x1, y1, x2, y2), M)
    cs = _center_shift(M, (x1, y1, x2, y2))

    stats.update({
        "ok": bool(after_corr >= before_corr - 1e-6 and after_corr > -1.0),
        "method": chosen,
        "fallback": fallback if fallback not in ("identity", None) else fallback,
        "scale": float(np.sqrt(abs(np.linalg.det(M[:, :2])))),
        "rotation_deg": float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))),
        "translation": [float(M[0, 2]), float(M[1, 2])],
        "center_shift": [float(cs[0]), float(cs[1])],
        "coarse_shift": [float(dx), float(dy)],
        "coarse_peak_ncc": float(peak),
        "corr_before": float(before_corr),
        "corr_after": float(after_corr),
        "corr_gain": float(after_corr - before_corr),
        "mae_before": float(before_mae),
        "mae_after": float(after_mae),
        "edge_support_before": float(before_edge),
        "edge_support_after": float(after_edge),
        "ecc_rho": float(rho),
        "ecc_iterations": int(iters),
        "ecc_converged": bool(converged),
        "candidates": [
            {"method": e["method"], "corr": float(e["corr"]), "scale": float(e["scale"]),
             "rotation_deg": float(e["rotation_deg"]),
             "center_shift": [float(e["center_shift"][0]), float(e["center_shift"][1])],
             "plausible": bool(e.get("plausible", False))}
            for e in entries
        ],
    })
    stats.update(flow)
    if chosen == "similarity_ecc":
        stats["fallback"] = None
    elif chosen == "template_translation":
        stats["fallback"] = "translation_only"
    elif chosen == "identity":
        stats["fallback"] = "identity"
    else:
        stats["fallback"] = chosen

    if not np.all(np.isfinite(M)):
        M = identity.copy()
        stats["method"] = "identity"
        stats["fallback"] = "nonfinite"
        stats["ok"] = False
    return M.astype(np.float32), stats

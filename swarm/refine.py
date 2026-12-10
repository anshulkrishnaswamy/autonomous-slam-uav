"""Per-pass rigid pose refinement for the multi-pass survey.

The passes are flown minutes apart, each on its own drifting GNSS and IMU estimate, so the same ground
is placed slightly differently by each pass. This module treats every pass as a rigid body (yaw, x, y,
z offset) and moves it onto a reference pass.

How it works: each pass is reduced to a coarse ground field, the lowest point in each 1 m cell, which
every pass sees whatever its tilt. A pass is aligned by FFT cross-correlation of that field against the
reference, inside a bounded shift window, with a bounded yaw search around the heading it already has;
the vertical offset is the median ground-height difference over the overlap. Bounds are physical: the
GNSS/IMU estimate is already within a few metres, so an alignment that wants to move a pass further
than that is not an alignment.

What this fixes: the mean displacement between passes.
What it cannot fix: drift inside a pass. A single pass disagrees with itself by 1 to 10 m at 1.3 m pose
error (measured by splitting each pass in time and aligning the halves, see survey_passes.py), which is
larger than the offsets between passes, so a rigid correction cannot bring the passes into agreement.
Refining the poses frame by frame needs correspondences between frames, which this pipeline does not
have: depth comes from the render, not from multi-view stereo. See ASSUMPTIONS.md.
"""
import numpy as np
from .world import RES, W, H

CELL = 1.0                       # ground field resolution (m)
MAX_SHIFT = 6                    # largest correction the alignment may apply (m)
YAW_RANGE = 3.0                  # largest heading correction (deg)
YAW_STEP = 0.5
MIN_OVERLAP = 0.3                # fraction of the smaller field that must overlap

NI, NJ = int(H * RES / CELL), int(W * RES / CELL)

IDENTITY = dict(yaw=0.0, dx=0.0, dy=0.0, dz=0.0)


def per_pass_points(frames, use_est=True):
    """World points for every frame, grouped by the pass that flew it."""
    from .reconstruct import frame_points
    out = {}
    for fr in frames:
        p = frame_points(fr, use_est=use_est)
        if len(p):
            out.setdefault(fr["pass_name"], []).append(p)
    return {k: np.concatenate(v) for k, v in out.items()}


def move(pts, tf):
    """Apply a rigid transform about the field centre. tf: yaw (deg), dx, dy, dz (m)."""
    th = np.deg2rad(tf["yaw"])
    c, s = np.cos(th), np.sin(th)
    cx, cy = W * RES / 2.0, H * RES / 2.0
    x, y = pts[:, 0] - cx, pts[:, 1] - cy
    return np.stack([cx + c * x - s * y + tf["dx"],
                     cy + s * x + c * y + tf["dy"],
                     pts[:, 2] + tf["dz"]], axis=1)


def ground_field(pts):
    """Lowest point per 1 m cell, NaN where the pass saw nothing. Ground is the one surface every pass
    sees, whatever its tilt, so it is what the alignment can lock onto."""
    ii = np.floor(pts[:, 1] / CELL).astype(int)
    jj = np.floor(pts[:, 0] / CELL).astype(int)
    ok = (ii >= 0) & (ii < NI) & (jj >= 0) & (jj < NJ)
    f = np.full((NI, NJ), np.nan)
    if not ok.any():
        return f
    flat = ii[ok] * NJ + jj[ok]
    z = pts[ok, 2]
    order = np.argsort(flat)
    uniq, start = np.unique(flat[order], return_index=True)
    f.ravel()[uniq] = np.minimum.reduceat(z[order], start)
    return f


def corr_peak(A, B, max_shift=MAX_SHIFT):
    """Best (di, dj) that shifts B onto A, by normalised cross-correlation of the filled cells.
    Restricted to a small shift window and to shifts that keep a real overlap, so a peak built on a
    handful of cells cannot win."""
    ma, mb = np.isfinite(A), np.isfinite(B)
    if not ma.any() or not mb.any():
        return 0, 0, -1.0
    A0 = np.where(ma, A - np.nanmean(A[ma]), 0.0)
    B0 = np.where(mb, B - np.nanmean(B[mb]), 0.0)
    s = (2 * NI, 2 * NJ)
    num = np.fft.irfft2(np.fft.rfft2(A0, s) * np.conj(np.fft.rfft2(B0, s)), s)
    den = np.fft.irfft2(np.fft.rfft2(ma.astype(float), s) * np.conj(np.fft.rfft2(mb.astype(float), s)), s)
    score = num / np.maximum(den, 1.0)
    valid = np.zeros_like(score, bool)
    valid[np.ix_(np.mod(np.arange(-max_shift, max_shift + 1), 2 * NI),
                 np.mod(np.arange(-max_shift, max_shift + 1), 2 * NJ))] = True
    valid &= (den >= MIN_OVERLAP * min(ma.sum(), mb.sum()))
    if not valid.any():
        return 0, 0, -1.0
    masked = np.where(valid, score, -np.inf)
    di, dj = np.unravel_index(np.argmax(masked), score.shape)
    if di > NI:
        di -= 2 * NI
    if dj > NJ:
        dj -= 2 * NJ
    return int(di), int(dj), float(masked[di % (2 * NI), dj % (2 * NJ)])


def align(pts, target, tf0=None, max_shift=MAX_SHIFT, yaw_range=YAW_RANGE, step=YAW_STEP):
    """Align one pass onto a target ground field. Returns (transform, score, overlap cells)."""
    tf0 = dict(tf0 or IDENTITY)
    best = None
    for dyaw in np.arange(-yaw_range, yaw_range + 1e-9, step):
        cand = dict(tf0)
        cand["yaw"] = tf0["yaw"] + float(dyaw)
        di, dj, sc = corr_peak(target, ground_field(move(pts, cand)), max_shift)
        if best is None or sc > best[0]:
            best = (sc, cand, di, dj)
    sc, cand, di, dj = best
    cand["dx"] += dj * CELL
    cand["dy"] += di * CELL
    f = ground_field(move(pts, cand))
    fs = np.full_like(f, np.nan)
    i0, j0 = max(0, di), max(0, dj)
    i1, j1 = min(NI, NI + di), min(NJ, NJ + dj)
    fs[i0:i1, j0:j1] = f[i0 - di:i1 - di, j0 - dj:j1 - dj]
    both = np.isfinite(fs) & np.isfinite(target)
    if both.sum() > 50:
        cand["dz"] += float(np.median(target[both] - fs[both]))
    return cand, round(sc, 3), int(both.sum())


def refine_passes(frames, reference, max_shift=MAX_SHIFT):
    """Transforms for every pass, each aligned onto the reference pass. The reference keeps its own
    estimate: a rigid correction can remove the disagreement between passes, not the drift they share."""
    pp = per_pass_points(frames)
    if reference not in pp:
        raise KeyError(reference)
    target = ground_field(pp[reference])
    tfs, report = {}, {}
    for name, pts in pp.items():
        if name == reference:
            tfs[name] = dict(IDENTITY)
            continue
        tf, sc, ov = align(pts, target, max_shift=max_shift)
        tfs[name] = tf
        report[name] = dict(yaw_deg=round(tf["yaw"], 2), dx_m=round(tf["dx"], 2),
                            dy_m=round(tf["dy"], 2), dz_m=round(tf["dz"], 2),
                            score=sc, overlap=ov)
    return tfs, report


def apply_transforms(frames, tfs):
    """A copy of the frames with each pass moved by its transform. Frames of a pass share it."""
    out = []
    for fr in frames:
        tf = tfs.get(fr["pass_name"])
        if tf is None:
            out.append(fr)
            continue
        g = dict(fr)
        g["pos_est"] = move(fr["pos_est"][None, :], tf)[0]
        g["yaw_est"] = float(fr["yaw_est"] + np.deg2rad(tf["yaw"]))
        out.append(g)
    return out


def half_split(frames, pass_name, max_shift=8):
    """Does one pass agree with itself? Align its second half onto its first half. A pass that needs a
    large correction here is drifting inside the pass, which no per-pass rigid transform can repair."""
    fr = [f for f in frames if f["pass_name"] == pass_name]
    if len(fr) < 8:
        return None
    from .reconstruct import frame_points
    h = len(fr) // 2
    a = np.concatenate([frame_points(f) for f in fr[:h]])
    b = np.concatenate([frame_points(f) for f in fr[h:]])
    tf, sc, ov = align(b, ground_field(a), max_shift=max_shift)
    return dict(pass_name=pass_name, shift_m=round(float(np.hypot(tf["dx"], tf["dy"])), 2),
                yaw_deg=round(tf["yaw"], 2), dz_m=round(tf["dz"], 2), score=sc, overlap=ov)

"""Relative alignment of two maps drawn in different, unknown frames
(translation only; yaw is assumed known from a compass)."""
import numpy as np
from .world import GW, GH


def shift2d(a, di, dj, fill=0.0):
    """Return b with b[i+di, j+dj] = a[i, j]; cells shifted off-grid are dropped."""
    out = np.full_like(a, fill)
    si0, si1 = max(0, -di), min(a.shape[0], a.shape[0] - di)
    sj0, sj1 = max(0, -dj), min(a.shape[1], a.shape[1] - dj)
    if si1 > si0 and sj1 > sj0:
        out[si0 + di:si1 + di, sj0 + dj:sj1 + dj] = a[si0:si1, sj0:sj1]
    return out


def _surface(l):
    occ = np.clip(l, 0, 4.0)
    p = np.pad(occ, 1)
    return (2 * occ + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 6.0


def correlate(peer_l, own_l, max_shift=70, min_cells=40):
    """Shift (di, dj) in cells so that peer cell (i, j) lands on own cell (i+di, j+dj).
    Returns (di, dj, score, ratio) or None when the evidence is too weak."""
    if (peer_l > 0.5).sum() < min_cells or (own_l > 0.5).sum() < min_cells:
        return None
    A, B = _surface(own_l), _surface(peer_l)
    c = np.fft.irfft2(np.conj(np.fft.rfft2(B)) * np.fft.rfft2(A), s=A.shape)
    norm = np.sqrt((A * A).sum() * (B * B).sum()) + 1e-9
    c = c / norm
    k = int(np.argmax(c))
    pi, pj = divmod(k, c.shape[1])
    peak = c[pi, pj]
    m = c.copy()
    for di in range(-4, 5):
        for dj in range(-4, 5):
            m[(pi + di) % c.shape[0], (pj + dj) % c.shape[1]] = -1
    second = m.max()
    di = pi if pi <= c.shape[0] // 2 else pi - c.shape[0]
    dj = pj if pj <= c.shape[1] // 2 else pj - c.shape[1]
    if abs(di) > max_shift or abs(dj) > max_shift:
        return None
    return int(di), int(dj), float(peak), float(peak / max(second, 1e-6))


def accept(res, min_score=0.30, min_ratio=1.25):
    return res is not None and res[2] >= min_score and res[3] >= min_ratio

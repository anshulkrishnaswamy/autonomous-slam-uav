"""Relative alignment of two elevation maps drawn in different, unknown frames.
Horizontal shift by FFT cross-correlation of the relief layers (yaw assumed known from a compass);
vertical offset as the median ground-height difference over the overlap."""
import numpy as np
from .world import GW, GH
from .slam import relief_of


def shift2d(a, di, dj, fill=0.0):
    """Return b with b[i+di, j+dj] = a[i, j]; cells shifted off-grid are dropped."""
    out = np.full_like(a, fill)
    si0, si1 = max(0, -di), min(a.shape[0], a.shape[0] - di)
    sj0, sj1 = max(0, -dj), min(a.shape[1], a.shape[1] - dj)
    if si1 > si0 and sj1 > sj0:
        out[si0 + di:si1 + di, sj0 + dj:sj1 + dj] = a[si0:si1, sj0:sj1]
    return out


def shift3d(a, di, dj, dk):
    """Shift a (NZ, H, W) voxel array by (di, dj, dk) cells, dropping what leaves the grid."""
    out = np.zeros_like(a)
    z0, z1 = max(0, -dk), min(a.shape[0], a.shape[0] - dk)
    i0, i1 = max(0, -di), min(a.shape[1], a.shape[1] - di)
    j0, j1 = max(0, -dj), min(a.shape[2], a.shape[2] - dj)
    if z1 > z0 and i1 > i0 and j1 > j0:
        out[z0 + dk:z1 + dk, i0 + di:i1 + di, j0 + dj:j1 + dj] = a[z0:z1, i0:i1, j0:j1]
    return out


def _known(top, n):
    return n > 0


def _feature(top, n):
    kn = _known(top, n)
    r = np.clip(relief_of(np.where(kn, top, 0.0), kn), 0, 6.0)
    p = np.pad(r, 1)
    return (2 * r + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 6.0, r


def correlate(peer_top, peer_n, own_top, own_n, max_shift=70, min_cells=40):
    """Shift (di, dj) in cells so that peer cell (i, j) lands on own cell (i+di, j+dj), plus the
    vertical offset dz to add to the peer's heights. Returns (di, dj, score, ratio, dz) or None."""
    A, ra = _feature(own_top, own_n)
    B, rb = _feature(peer_top, peer_n)
    if (ra > 1.0).sum() < min_cells or (rb > 1.0).sum() < min_cells:
        return None
    c = np.fft.irfft2(np.conj(np.fft.rfft2(B)) * np.fft.rfft2(A), s=A.shape)
    c = c / (np.sqrt((A * A).sum() * (B * B).sum()) + 1e-9)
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
    # vertical offset: ground cells (low relief) known in both
    pt, pn = shift2d(peer_top, di, dj, -99.0), shift2d(peer_n, di, dj, 0)
    prel = shift2d(rb, di, dj, 9.0)
    ov = (pn > 0) & (own_n > 0) & (prel < 0.4) & (ra < 0.4)
    dz = float(np.median(own_top[ov] - pt[ov])) if ov.sum() >= 30 else 0.0
    return int(di), int(dj), float(peak), float(peak / max(second, 1e-6)), dz


def accept(res, min_score=0.30, min_ratio=1.25):
    return res is not None and res[2] >= min_score and res[3] >= min_ratio

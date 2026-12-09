"""Occupancy-grid mapping with correlative scan-to-map matching (2-DoF)."""
import numpy as np
from .world import RES, W, H, MAX_RANGE

L_OCC, L_FREE, L_MIN, L_MAX = 0.85, -0.4, -4.0, 4.0
PEN, GAIN = 6.0, 1.0
HIT_PUSH = 0.15   # endpoint pushed into the cell so it lands near the cell centre, not on the face


class Grid:
    def __init__(self):
        self.l = np.zeros((H, W), dtype=np.float32)
        self.seen = np.zeros((H, W), dtype=bool)
        self.dirty = np.zeros((H, W), dtype=bool)   # changed since last broadcast

    def integrate(self, x, y, ang, rng, hit):
        steps = np.arange(0.0, MAX_RANGE, RES * 0.5)
        for a, r, h in zip(ang, rng, hit):
            s = steps[steps < r - RES * 0.5]
            fi = np.clip(((y + np.sin(a) * s) / RES).astype(int), 0, H - 1)
            fj = np.clip(((x + np.cos(a) * s) / RES).astype(int), 0, W - 1)
            idx = np.unique(fi * W + fj)
            self._add(idx, L_FREE)
            if h:
                oi = int((y + np.sin(a) * (r + HIT_PUSH)) / RES)
                oj = int((x + np.cos(a) * (r + HIT_PUSH)) / RES)
                if 0 <= oi < H and 0 <= oj < W:
                    self._add(np.array([oi * W + oj]), L_OCC)

    def _add(self, flat, v):
        i, j = flat // W, flat % W
        self.l[i, j] = np.clip(self.l[i, j] + v, L_MIN, L_MAX)
        self.seen[i, j] = True
        self.dirty[i, j] = True

    def occupied_mask(self):
        return self.l > 0.5

    def free_mask(self):
        return self.seen & (self.l < -0.4)

    def take_delta(self, cap=400):
        idx = np.flatnonzero(self.dirty.ravel())[:cap]
        self.dirty.ravel()[idx] = False
        vals = np.round(self.l.ravel()[idx] * 10).astype(int)
        return [[int(a), int(b)] for a, b in zip(idx, vals)]

    def adopt(self, delta):
        """Take peer cells only where this drone has no observation of its own."""
        flat_l, flat_s = self.l.ravel(), self.seen.ravel()
        for k, v in delta:
            if not flat_s[k]:
                flat_l[k] = v / 10.0
                flat_s[k] = True


def match(grid, ex, ey, ang, rng, hit, search=0.2, step=0.1):
    """Find the (dx,dy) shift of the estimated pose that best aligns the scan's
    hit points with occupied cells already in the map. Returns (dx, dy, score)."""
    if hit.sum() < 6 or grid.occupied_mask().sum() < 30:
        return 0.0, 0.0, 0.0
    sm = np.clip(grid.l, -1.5, L_MAX)   # signed: known-free cells count against a hit
    for _ in range(2):   # blur so the score has a gradient inside a cell
        p = np.pad(sm, 1, mode="edge")
        sm = (2 * sm + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 6.0
    hx = np.cos(ang[hit]) * (rng[hit] + HIT_PUSH)
    hy = np.sin(ang[hit]) * (rng[hit] + HIT_PUSH)

    def sample(px, py):   # bilinear lookup at metric coordinates
        u = np.clip(px / RES - 0.5, 0, W - 1.001)
        v = np.clip(py / RES - 0.5, 0, H - 1.001)
        j0, i0 = u.astype(int), v.astype(int)
        fu, fv = u - j0, v - i0
        return (sm[i0, j0] * (1 - fu) * (1 - fv) + sm[i0, j0 + 1] * fu * (1 - fv)
                + sm[i0 + 1, j0] * (1 - fu) * fv + sm[i0 + 1, j0 + 1] * fu * fv)

    best = (-1e9, 0.0, 0.0)
    offs = np.round(np.arange(-search, search + 1e-9, step), 3)
    base = sample(ex + hx, ey + hy).sum()
    for dx in offs:
        for dy in offs:
            sc = sample(ex + dx + hx, ey + dy + hy).sum() - PEN * (dx * dx + dy * dy)
            if sc > best[0]:
                best = (sc, dx, dy)
    if best[0] - base < GAIN:   # require a clear improvement
        return 0.0, 0.0, float(base)
    return best[1], best[2], best[0]

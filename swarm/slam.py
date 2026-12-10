"""2.5-D elevation mapping and correlative scan-to-map matching (x, y plus a z offset).

Map choice: a 2.5-D elevation map (one top-surface height per 0.5 m cell plus a hit count),
not a 3-D occupancy grid. Reasons: the world and the lidar only produce top surfaces and wall
faces, there are no overhangs or bridges to represent; 160 x 120 cells of one float is about
50x smaller than a 160 x 120 x 40 voxel grid, which matters because maps are gossiped over a lossy
radio; and a drone planning at altitude needs exactly "how tall is the thing under me".
Cost: it cannot represent anything with free space under it. [ASSUMED]"""
import numpy as np
from .world import RES, GW as W, GH as H, MAX_RANGE, AZ, EL, STEEP

NONE = -99.0
JUMP = 0.5          # a hit this far above the stored top raises it (sees a taller thing)
PEN, GAIN = 6.0, 3.0
WS, WH = 0.1, 3.0     # weights of the ground-elevation term and the wall-relief term


class Scan:
    """Hit points relative to the drone (own frame axes): hx, hy, hz and a steep flag."""
    def __init__(self, hx, hy, hz, steep):
        self.hx, self.hy, self.hz, self.steep = hx, hy, hz, steep

    @staticmethod
    def from_ranges(r, hit):
        ce, se = np.cos(EL), np.sin(EL)
        hx = (r * ce[None, :] * np.cos(AZ)[:, None])
        hy = (r * ce[None, :] * np.sin(AZ)[:, None])
        hz = r * se[None, :] * np.ones_like(hx)
        push = np.where(STEEP[None, :], 0.0, 0.2)       # shallow hits land on a wall face: nudge into the cell
        hx = hx + push * np.cos(AZ)[:, None]
        hy = hy + push * np.sin(AZ)[:, None]
        st = np.broadcast_to(STEEP[None, :], hx.shape)
        # interpolate between neighbouring elevation beams on the same azimuth when both hit the
        # same smooth surface, so the ground is covered between the lidar rings
        X, Y, Z, S = [hx[hit]], [hy[hit]], [hz[hit]], [st[hit]]
        both = hit[:, :-1] & hit[:, 1:]
        dxy = np.hypot(hx[:, 1:] - hx[:, :-1], hy[:, 1:] - hy[:, :-1])
        dz = np.abs(hz[:, 1:] - hz[:, :-1])
        ok = both & (dxy < 7.0) & (dz < 1.5) & st[:, :-1] & st[:, 1:]
        for f in (0.2, 0.4, 0.6, 0.8):
            X.append(((1 - f) * hx[:, :-1] + f * hx[:, 1:])[ok])
            Y.append(((1 - f) * hy[:, :-1] + f * hy[:, 1:])[ok])
            Z.append(((1 - f) * hz[:, :-1] + f * hz[:, 1:])[ok])
            S.append(np.ones(ok.sum(), bool))
        return Scan(np.concatenate(X), np.concatenate(Y), np.concatenate(Z), np.concatenate(S))


class Grid:
    def __init__(self):
        self.top = np.full((H, W), NONE, np.float32)
        self.n = np.zeros((H, W), np.uint8)
        self.sent = np.full((H, W), NONE, np.float32)    # last value broadcast, for deltas
        self._sm = None

    @property
    def known(self):
        return self.n > 0

    def integrate(self, x, y, z, scan):
        px, py, pz = x + scan.hx, y + scan.hy, z + scan.hz
        j = (px / RES).astype(int); i = (py / RES).astype(int)
        ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        i, j, pz, st = i[ok], j[ok], pz[ok], scan.steep[ok]
        if not len(i):
            return
        k = i * W + j
        uk, inv = np.unique(k, return_inverse=True)
        zmax = np.full(len(uk), -1e9); np.maximum.at(zmax, inv, pz)
        ssum = np.bincount(inv, weights=np.where(st, pz, 0.0), minlength=len(uk))
        scnt = np.bincount(inv, weights=st.astype(float), minlength=len(uk))
        has = scnt > 0
        zs = np.where(has, ssum / np.maximum(scnt, 1), zmax)
        top = self.top.ravel(); n = self.n.ravel()
        cur = top[uk]; new = n[uk] == 0
        upd = np.where(new, zs, cur)
        upd = np.where(~new & has, cur + 0.3 * (zs - cur), upd)
        upd = np.where(~new & (zmax > upd + JUMP), zmax, upd)
        top[uk] = upd
        n[uk] = np.minimum(n[uk].astype(int) + 1, 255)
        self._sm = None

    # ---- derived layers ------------------------------------------------------------
    def filled(self):
        """Known mask and top heights with one-cell holes filled from their neighbours."""
        kn = self.n > 0
        t = np.where(kn, self.top, 0.0)
        pk = np.pad(kn.astype(np.float32), 1); pt = np.pad(t, 1)
        cnt = pk[:-2, 1:-1] + pk[2:, 1:-1] + pk[1:-1, :-2] + pk[1:-1, 2:]
        sm = pt[:-2, 1:-1] + pt[2:, 1:-1] + pt[1:-1, :-2] + pt[1:-1, 2:]
        fill = ~kn & (cnt >= 3)
        top = np.where(fill, sm / np.maximum(cnt, 1), np.where(kn, self.top, NONE))
        return kn | fill, top.astype(np.float32)

    def relief(self, top=None, known=None, r=4):
        """Height above the lowest known cell within r cells: bumps up on walls, ridges, boxes."""
        if known is None:
            known, top = self.filled()
        return relief_of(top, known, r)

    def smooth(self):
        """Blurred top and relief for matching, cached until the next integrate()."""
        if self._sm is None:
            kn, top = self.filled()
            t = np.where(kn, top, 0.0); k = kn.astype(np.float32)
            for _ in range(2):
                pt, pk = np.pad(t, 1, mode="edge"), np.pad(k, 1, mode="edge")
                t = (2 * t + pt[:-2, 1:-1] + pt[2:, 1:-1] + pt[1:-1, :-2] + pt[1:-1, 2:]) / 6.0
                k = (2 * k + pk[:-2, 1:-1] + pk[2:, 1:-1] + pk[1:-1, :-2] + pk[1:-1, 2:]) / 6.0
            Ts = np.where(k > 0.2, t / np.maximum(k, 1e-6), np.nan).astype(np.float32)
            rel = self.relief(top, kn)
            R = np.clip(rel, 0, 6) / 6.0
            for _ in range(2):
                p = np.pad(R, 1, mode="edge")
                R = (2 * R + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 6.0
            self._sm = (Ts, R.astype(np.float32))
        return self._sm

    def take_delta(self, cap=400, rng=None, thresh=0.3):
        """Cells whose top changed by more than thresh since last sent, as [index, top*10]."""
        ch = (self.n > 0) & (np.abs(self.top - self.sent) > thresh)
        idx = np.flatnonzero(ch.ravel())
        if len(idx) > cap:
            idx = (rng or np.random.default_rng(0)).choice(idx, cap, replace=False)
        self.sent.ravel()[idx] = self.top.ravel()[idx]
        return [[int(k), int(round(float(v) * 10))] for k, v in zip(idx, self.top.ravel()[idx])]


def relief_of(top, known, r=4):
    big = np.where(known, top, 1e6).astype(np.float32)
    p = np.pad(big, r, constant_values=1e6)
    lo = big.copy()
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di == 0 and dj == 0:
                continue
            lo = np.minimum(lo, p[r + di:r + di + big.shape[0], r + dj:r + dj + big.shape[1]])
    return np.where(known, top - lo, 0.0).astype(np.float32)


def _bilinear(m, px, py):
    u = np.clip(px / RES - 0.5, 0, W - 1.001)
    v = np.clip(py / RES - 0.5, 0, H - 1.001)
    j0, i0 = u.astype(int), v.astype(int)
    fu, fv = u - j0, v - i0
    return (m[i0, j0] * (1 - fu) * (1 - fv) + m[i0, j0 + 1] * fu * (1 - fv)
            + m[i0 + 1, j0] * (1 - fu) * fv + m[i0 + 1, j0 + 1] * fu * fv)


def match(grid, e, scan, search=0.2, step=0.1, pen=None, gain=None):
    """Find (dx, dy, dz) correcting the estimated pose e=(x,y,z) so the scan agrees with the map.
    Steep returns (ground, roofs) are compared with the map's elevations; shallow returns (wall
    faces) are scored against the map's relief. dz is the median elevation residual.
    Returns (dx, dy, dz, score). All-zero when the evidence is weak."""
    if grid.known.sum() < 300:
        return 0.0, 0.0, 0.0, 0.0
    Ts, R = grid.smooth()
    st = scan.steep
    hx, hy, hz = scan.hx, scan.hy, scan.hz
    sx, sy, sz = hx[st], hy[st], hz[st]
    wx, wy = hx[~st], hy[~st]
    if len(sx) < 25 and len(wx) < 6:
        return 0.0, 0.0, 0.0, 0.0
    # pull the points' rows to a manageable number
    if len(sx) > 300:
        k = np.linspace(0, len(sx) - 1, 300).astype(int); sx, sy, sz = sx[k], sy[k], sz[k]
    if len(wx) > 150:
        k = np.linspace(0, len(wx) - 1, 150).astype(int); wx, wy = wx[k], wy[k]
    CAP = 0.8
    r0 = e[2] + sz - _bilinear(np.nan_to_num(Ts, nan=0.0), e[0] + sx, e[1] + sy)
    flat = _bilinear(R, e[0] + sx, e[1] + sy) < 0.06          # only flat, well-mapped ground informs z
    v0 = (~np.isnan(_bilinear(Ts, e[0] + sx, e[1] + sy)) & flat) if len(sx) else np.array([], bool)
    dzm = float(np.median(r0[v0])) if v0.sum() >= 25 else 0.0
    dzm = float(np.clip(dzm, -0.4, 0.4))
    Tz = np.nan_to_num(Ts, nan=1e3)

    def score(dx, dy):
        s = 0.0
        if len(sx):
            t = _bilinear(Tz, e[0] + dx + sx, e[1] + dy + sy)
            r = np.where(t > 500, CAP, np.minimum(np.abs(e[2] + sz - t - dzm), CAP))
            s -= WS * r.sum()
        if len(wx):
            s += WH * _bilinear(R, e[0] + dx + wx, e[1] + dy + wy).sum()
        return s - (PEN if pen is None else pen) * (dx * dx + dy * dy)

    best = (-1e18, 0.0, 0.0)
    base = score(0.0, 0.0)
    offs = np.round(np.arange(-search, search + 1e-9, step), 3)
    for dx in offs:
        for dy in offs:
            sc = score(dx, dy)
            if sc > best[0]:
                best = (sc, dx, dy)
    ok = best[0] - base >= (GAIN if gain is None else gain)
    dz = -dzm if v0.sum() >= 25 else 0.0     # estimate too high by dzm -> lower it
    return (best[1] if ok else 0.0), (best[2] if ok else 0.0), dz, float(best[0])

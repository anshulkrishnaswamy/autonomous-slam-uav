"""3-D occupancy mapping and scan matching.

Map: a full 3-D voxel occupancy grid at 0.5 m, log-odds in int8. The output of the system is a
3-D vector file, so the map has to be volumetric: an elevation map cannot describe a wall face, an
underside or a doorway. Cost: 48 x 120 x 160 = 921,600 voxels = 0.9 MB per drone at int8 (plus the
same again to track what has already been broadcast), and map deltas are large enough to matter on a
lossy radio (see README).

Scan matching still works on the map's top-surface projection: a drone flying at altitude mostly sees
ground and wall tops, and the projected height field carries that constraint without a 3-D search.
"""
import base64
import os
import numpy as np
from .world import RES, GW as W, GH as H, MAX_RANGE, AZ, EL, STEEP

S = max(1, int(round(float(os.environ.get("VOX_RES", 0.5)) / RES)))   # integer stride in 0.5 m cells
VOX = S * RES                                                        # voxel edge actually used (m); 0.5, 1.0, 1.5, 2.0
NVX, NVY, NVZ = W // S, H // S, 48 // S        # voxels per axis
NZ = NVZ
VW = NVX * NVY * NVZ
L_MAX, L_MIN = 6, -6
PEN, GAIN = 6.0, 3.0
WS, WH = 0.1, 3.0     # weights of the ground-elevation term and the wall-relief term
STEP = 0.25           # ray marching step (m)
OCC_T = 2             # a voxel counts as occupied after this many hits (single stray returns are dropped)
JUMP = 0.5            # a hit this far above the stored cell top raises it (sees a taller thing)


class Scan:
    """One lidar scan. The range grid (directions, ranges, hit flags) drives the voxel ray march;
    hx/hy/hz/steep are the flat list of hit points in the drone's frame, with points interpolated
    between neighbouring elevation beams on the same azimuth when both land on one smooth surface,
    so the ground is covered between the lidar rings."""
    def __init__(self, dx, dy, dz, r, hit):
        self.dx, self.dy, self.dz, self.r, self.hit = dx, dy, dz, r, hit
        ce, se = np.cos(EL), np.sin(EL)
        rr = np.where(hit, r, 0.0)
        push = np.where(STEEP[None, :], 0.0, 0.2)      # shallow hits land on a wall face: nudge into the cell
        hx = rr * ce[None, :] * np.cos(AZ)[:, None] + push * np.cos(AZ)[:, None]
        hy = rr * ce[None, :] * np.sin(AZ)[:, None] + push * np.sin(AZ)[:, None]
        hz = rr * se[None, :] * np.ones_like(hx)
        st = np.broadcast_to(STEEP[None, :], hx.shape)
        X, Y, Z, S = [hx[hit]], [hy[hit]], [hz[hit]], [st[hit]]
        both = hit[:, :-1] & hit[:, 1:]
        dxy = np.hypot(hx[:, 1:] - hx[:, :-1], hy[:, 1:] - hy[:, :-1])
        dhz = np.abs(hz[:, 1:] - hz[:, :-1])
        ok = both & (dxy < 7.0) & (dhz < 1.5) & st[:, :-1] & st[:, 1:]
        for f in (0.2, 0.4, 0.6, 0.8):
            X.append(((1 - f) * hx[:, :-1] + f * hx[:, 1:])[ok])
            Y.append(((1 - f) * hy[:, :-1] + f * hy[:, 1:])[ok])
            Z.append(((1 - f) * hz[:, :-1] + f * hz[:, 1:])[ok])
            S.append(np.ones(int(ok.sum()), bool))
        self.hx, self.hy, self.hz, self.steep = (np.concatenate(X), np.concatenate(Y),
                                                 np.concatenate(Z), np.concatenate(S))
        self.nhit = len(self.hx)

    @staticmethod
    def from_ranges(r, hit):
        ce, se = np.cos(EL), np.sin(EL)
        dx = np.broadcast_to((ce[None, :] * np.cos(AZ)[:, None]), r.shape).copy()
        dy = np.broadcast_to((ce[None, :] * np.sin(AZ)[:, None]), r.shape).copy()
        dz = np.broadcast_to(se[None, :], r.shape).copy()
        return Scan(dx, dy, dz, r, hit)


class Vox:
    def __init__(self):
        self.h = np.zeros((NZ, NVY, NVX), np.uint8)      # hit count per voxel
        self.zs = np.zeros((H, W), np.float32)           # sum of steep-hit heights per column (0.5 m grid)
        self.zc = np.zeros((H, W), np.uint16)            # number of steep hits per column
        self.sent = np.zeros((NZ, NVY, NVX), np.uint8)   # last value broadcast (delta tracking)
        self.ctop = np.full((H, W), -99.0, np.float32)   # cell top surface (0.5 m), from every hit
        self.cn = np.zeros((H, W), np.uint8)             # hits per cell
        self._top = None
        self._cells = None

    # ---- geometry ------------------------------------------------------------------
    @staticmethod
    def index(px, py, pz):
        j = (px / VOX).astype(int)
        i = (py / VOX).astype(int)
        k = (pz / VOX).astype(int)
        ok = (i >= 0) & (i < NVY) & (j >= 0) & (j < NVX) & (k >= 0) & (k < NZ)
        return k * (NVY * NVX) + i * NVX + j, ok

    def integrate(self, pos, scan):
        """Mark free along every ray and occupied at every hit (log-odds, clipped)."""
        x, y, z = pos
        n = int(MAX_RANGE / STEP)
        s = np.arange(1, n + 1) * STEP                       # (n,)
        rmax = np.where(scan.hit, scan.r, MAX_RANGE)
        use = s[None, :] < (rmax.ravel()[:, None] - 0.3)
        ddx, ddy, ddz = scan.dx.ravel()[:, None], scan.dy.ravel()[:, None], scan.dz.ravel()[:, None]
        dx = (ddx * s[None, :]).ravel()
        dy = (ddy * s[None, :]).ravel()
        dz = (ddz * s[None, :]).ravel()
        m = use.ravel()
        hk, hok = self.index(x + scan.hx, y + scan.hy, z + scan.hz)
        hf = self.h.reshape(-1)
        np.add.at(hf, hk[hok], 1)                        # saturating hit count
        np.minimum(hf, 255, out=hf)
        st = scan.steep                                 # mean height layer for scan matching
        if st.any():
            px = x + scan.hx[st]; py = y + scan.hy[st]; pz = z + scan.hz[st]
            j = (px / RES).astype(int); i = (py / RES).astype(int)
            ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            np.add.at(self.zs, (i[ok], j[ok]), pz[ok])
            np.add.at(self.zc, (i[ok], j[ok]), 1)
        # per-cell top surface from every hit: the layer scan matching runs on. A cell seen only by a
        # shallow beam still gets its surface height, which is what keeps the matching input dense.
        px, py, pz = x + scan.hx, y + scan.hy, z + scan.hz
        j = (px / RES).astype(int); i = (py / RES).astype(int)
        ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        i, j, pz, st = i[ok], j[ok], pz[ok], scan.steep[ok]
        if len(i):
            k = i * W + j
            uk, inv = np.unique(k, return_inverse=True)
            zmax = np.full(len(uk), -1e9); np.maximum.at(zmax, inv, pz)
            ssum = np.bincount(inv, weights=np.where(st, pz, 0.0), minlength=len(uk))
            scnt = np.bincount(inv, weights=st.astype(float), minlength=len(uk))
            has = scnt > 0
            zs = np.where(has, ssum / np.maximum(scnt, 1), zmax)
            top = self.ctop.ravel(); n = self.cn.ravel()
            cur = top[uk]; new = n[uk] == 0
            upd = np.where(new, zs, cur)
            upd = np.where(~new & has, cur + 0.3 * (zs - cur), upd)
            upd = np.where(~new & (zmax > upd + JUMP), zmax, upd)
            top[uk] = upd
            n[uk] = np.minimum(n[uk].astype(int) + 1, 255)
        self._top = None
        self._cells = None

    def occupied(self, thr=OCC_T):
        return self.h >= thr

    # ---- projections ---------------------------------------------------------------
    def top(self):
        """Top-surface projection: highest occupied voxel per column, plus its height and a count.
        Used for display, alignment and 2-D scan matching."""
        if self._top is None:
            occ = self.occupied()
            has = occ.any(axis=0)
            k = NZ - 1 - np.argmax(occ[::-1], axis=0)          # highest occupied voxel
            kb = np.argmax(occ, axis=0)                        # lowest occupied voxel
            top = np.where(has, (k + 0.5) * VOX, -99.0).astype(np.float32)
            base = np.where(has, (kb + 0.5) * VOX, -99.0).astype(np.float32)
            n = occ.sum(axis=0).astype(np.uint8)
            if S > 1:                      # planning and alignment stay on the 0.5 m grid
                top = np.repeat(np.repeat(top, S, 0), S, 1)[:H, :W]
                base = np.repeat(np.repeat(base, S, 0), S, 1)[:H, :W]
                n = np.repeat(np.repeat(n, S, 0), S, 1)[:H, :W]
            self._top = (top, n, base)
        return self._top

    @property
    def top_h(self):
        return self.top()[0]

    @property
    def top_n(self):
        return self.top()[1]

    @property
    def base(self):
        return self.top()[2]

    def cells(self):
        """Cell-resolution top surface and known mask: what scan matching and alignment run on.
        One-cell holes are filled from three known neighbours, so the input stays dense between
        lidar rings. This is a projection of the same hit points, not of the occupied voxels."""
        if self._cells is None:
            kn = self.cn > 0
            t = np.where(kn, self.ctop, 0.0)
            pk = np.pad(kn.astype(np.float32), 1); pt = np.pad(t, 1)
            cnt = pk[:-2, 1:-1] + pk[2:, 1:-1] + pk[1:-1, :-2] + pk[1:-1, 2:]
            sm = pt[:-2, 1:-1] + pt[2:, 1:-1] + pt[1:-1, :-2] + pt[1:-1, 2:]
            fill = ~kn & (cnt >= 3)
            top = np.where(fill, sm / np.maximum(cnt, 1), np.where(kn, self.ctop, -99.0))
            self._cells = (top.astype(np.float32), (kn | fill))
        return self._cells

    def height(self):
        """Mean steep-hit height per column with one-cell holes filled; used by scan matching."""
        kn = self.zc > 0
        t = np.where(kn, self.zs / np.maximum(self.zc, 1), 0.0).astype(np.float32)
        pk = np.pad(kn.astype(np.float32), 1); pt = np.pad(t, 1)
        cnt = pk[:-2, 1:-1] + pk[2:, 1:-1] + pk[1:-1, :-2] + pk[1:-1, 2:]
        sm = pt[:-2, 1:-1] + pt[2:, 1:-1] + pt[1:-1, :-2] + pt[1:-1, 2:]
        fill = ~kn & (cnt >= 3)
        top = np.where(fill, sm / np.maximum(cnt, 1), np.where(kn, t, -99.0))
        return top.astype(np.float32), (kn | fill).astype(np.uint8)

    @property
    def known(self):
        return self.top()[1] > 0

    def nbytes(self):
        return self.h.nbytes + self.sent.nbytes + self.ctop.nbytes + self.cn.nbytes

    # ---- gossip deltas --------------------------------------------------------------
    def take_delta(self, cap=4000, rng=None, thresh=0):
        """Voxels whose log-odds changed since the last broadcast, packed as uint32 index + int8 value."""
        ch = np.flatnonzero((self.h != self.sent).reshape(-1))
        if len(ch) > cap:
            ch = (rng or np.random.default_rng(0)).choice(ch, cap, replace=False)
            ch.sort()
        vals = self.h.reshape(-1)[ch]
        self.sent.reshape(-1)[ch] = vals
        return ch.astype(np.uint32), vals.astype(np.uint8)

    def apply_delta(self, idx, vals):
        self.h.reshape(-1)[idx] = vals
        self._top = None


def pack(idx, vals):
    """Wire format: base64 of (uint32 index, uint8 hit count) pairs - 5 bytes per voxel, ~6.7 bytes of JSON."""
    b = np.empty(len(idx) * 5, np.uint8)
    b[0::5] = idx.view(np.uint8).reshape(-1, 4)[:, 0]
    b[1::5] = idx.view(np.uint8).reshape(-1, 4)[:, 1]
    b[2::5] = idx.view(np.uint8).reshape(-1, 4)[:, 2]
    b[3::5] = idx.view(np.uint8).reshape(-1, 4)[:, 3]
    b[4::5] = vals.view(np.uint8)
    return base64.b64encode(b.tobytes()).decode("ascii")


def unpack(s):
    b = np.frombuffer(base64.b64decode(s), np.uint8)
    n = len(b) // 5
    idx = np.empty(n, np.uint32)
    idx.view(np.uint8).reshape(-1, 4)[:, 0] = b[0::5][:n]
    idx.view(np.uint8).reshape(-1, 4)[:, 1] = b[1::5][:n]
    idx.view(np.uint8).reshape(-1, 4)[:, 2] = b[2::5][:n]
    idx.view(np.uint8).reshape(-1, 4)[:, 3] = b[3::5][:n]
    vals = b[4::5][:n].view(np.uint8)
    return idx, vals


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


def _smooth(top, known):
    t = np.where(known, top, 0.0); k = known.astype(np.float32)
    for _ in range(2):
        pt, pk = np.pad(t, 1, mode="edge"), np.pad(k, 1, mode="edge")
        t = (2 * t + pt[:-2, 1:-1] + pt[2:, 1:-1] + pt[1:-1, :-2] + pt[1:-1, 2:]) / 6.0
        k = (2 * k + pk[:-2, 1:-1] + pk[2:, 1:-1] + pk[1:-1, :-2] + pk[1:-1, 2:]) / 6.0
    Ts = np.where(k > 0.2, t / np.maximum(k, 1e-6), np.nan).astype(np.float32)
    R = np.clip(relief_of(top, known), 0, 6) / 6.0
    for _ in range(2):
        p = np.pad(R, 1, mode="edge")
        R = (2 * R + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 6.0
    return Ts, R.astype(np.float32)


class TopView:
    """Cached smoothed projection of a voxel grid, for matching."""
    def __init__(self, top, n):
        self.Ts, self.R = _smooth(top, n > 0)
        self.known = n > 0


def match(top, n, e, scan, search=0.2, step=0.1, pen=None, gain=None, cache=None):
    """Correlative scan matching against the top-surface projection of the voxel map.
    Returns (dx, dy, dz, score); all zero when the evidence is weak."""
    if (n > 0).sum() < 300:
        return 0.0, 0.0, 0.0, 0.0
    tv = cache if cache is not None else TopView(top, n)
    Ts, R = tv.Ts, tv.R
    st = scan.steep
    hx, hy, hz = scan.hx, scan.hy, scan.hz
    sx, sy, sz = hx[st], hy[st], hz[st]
    wx, wy = hx[~st], hy[~st]
    if len(sx) < 25 and len(wx) < 6:
        return 0.0, 0.0, 0.0, 0.0
    if len(sx) > 300:
        k = np.linspace(0, len(sx) - 1, 300).astype(int); sx, sy, sz = sx[k], sy[k], sz[k]
    if len(wx) > 150:
        k = np.linspace(0, len(wx) - 1, 150).astype(int); wx, wy = wx[k], wy[k]
    CAP = 0.8
    Tz = np.nan_to_num(Ts, nan=1e3)
    if len(sx):
        t0 = _bilinear(Tz, e[0] + sx, e[1] + sy)
        flat = _bilinear(R, e[0] + sx, e[1] + sy) < 0.06       # only flat, well-mapped ground informs z
        v0 = (t0 < 500) & flat
        dzm = float(np.clip(np.median(e[2] + sz[v0] - t0[v0]), -0.4, 0.4)) if v0.sum() >= 25 else 0.0
    else:
        v0 = np.array([], bool); dzm = 0.0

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
    for dx in np.round(np.arange(-search, search + 1e-9, step), 3):
        for dy in np.round(np.arange(-search, search + 1e-9, step), 3):
            sc = score(dx, dy)
            if sc > best[0]:
                best = (sc, dx, dy)
    ok = best[0] - base >= (GAIN if gain is None else gain)
    dz = -dzm if v0.sum() >= 25 else 0.0
    return (best[1] if ok else 0.0), (best[2] if ok else 0.0), dz, float(best[0])

"""Simulated environment: a height field (terrain) with obstacles that have height.
Ground truth lives here and is only read by the sensor model, the radio model and
the metrics code, never by the drone logic."""
import numpy as np

RES = 0.5          # metres per cell
W, H = 100, 70     # cells -> 50 m x 35 m
GW, GH = 160, 120  # drone/map grids: 80 m x 60 m, larger than the world so any start offset fits
MAX_RANGE = 14.0
CEIL = 16.0        # geofence ceiling in a drone's own z frame (m)
CLEAR = 2.5        # vertical clearance a drone keeps above whatever is under it (m)
FLY_MAX = CEIL - CLEAR   # surfaces taller than this cannot be overflown

# lidar: 72 azimuths x 12 elevations (-70 to +18 deg), so it sees terrain below and structure above
AZ = np.linspace(-np.pi, np.pi, 72, endpoint=False)
EL = np.deg2rad([-70, -62, -54, -46, -38, -30, -22, -14, -6, 2, 10, 18])
STEPS = np.arange(0.3, MAX_RANGE, 0.25)
STEEP = EL <= np.deg2rad(-25)       # rays that mostly see upward-facing surfaces (ground, roofs)


def build_world():
    """Return (terrain, obstacle_height), both (H, W) in metres."""
    ys, xs = np.mgrid[0:H, 0:W]
    x, y = (xs + .5) * RES, (ys + .5) * RES
    terr = 0.05 * x + 0.5 * np.sin(x / 6.0) * np.cos(y / 7.0)
    gap = 1.0 - 0.85 * np.exp(-((y - 17.0) / 3.5) ** 2)         # a saddle through the ridge
    terr += 7.0 * np.exp(-((x - 26.0) / 3.2) ** 2) * gap          # north-south ridge
    terr += 3.5 * np.exp(-((x - 42.0) ** 2 + (y - 26.0) ** 2) / (2 * 5.0 ** 2))   # hill
    terr += 3.0 * np.exp(-((x - 10.0) ** 2 + (y - 27.0) ** 2) / (2 * 4.0 ** 2))   # hill
    terr = terr.astype(np.float32)
    o = np.zeros((H, W), np.float32)

    def box(x0, y0, x1, y1, h):
        o[y0:y1 + 1, x0:x1 + 1] = np.maximum(o[y0:y1 + 1, x0:x1 + 1], h)

    o[0, :] = o[-1, :] = 30.0
    o[:, 0] = o[:, -1] = 30.0
    box(30, 0, 31, 24, 20.0); box(30, 32, 31, 69, 20.0)      # tall wall with a doorway (cannot be overflown)
    box(62, 0, 63, 40, 20.0); box(62, 48, 63, 69, 20.0)      # second tall wall, doorway
    box(0, 35, 22, 36, 9.0); box(28, 35, 30, 36, 9.0)        # low divider: can be overflown
    box(40, 20, 52, 21, 4.5); box(40, 44, 55, 45, 4.5)       # low obstacles
    box(75, 18, 76, 52, 6.0); box(84, 10, 85, 30, 8.0)       # east clutter
    box(42, 8, 46, 12, 18.0); box(15, 50, 19, 54, 18.0)     # pillars: tall
    return terr, o


class World:
    def __init__(self, seed=0, terrain=True):
        t, o = build_world()
        if not terrain:
            t = np.zeros_like(t)
        self.terrain, self.obsh = t, o
        self.surface = (t + o).astype(np.float32)
        self.rng = np.random.default_rng(seed)

    def _cell(self, x, y):
        return (np.clip((np.asarray(y) / RES).astype(int), 0, H - 1),
                np.clip((np.asarray(x) / RES).astype(int), 0, W - 1))

    def inside(self, x, y):
        return (np.asarray(x) >= 0) & (np.asarray(y) >= 0) & (np.asarray(x) < W * RES) & (np.asarray(y) < H * RES)

    def surf(self, x, y):
        i, j = self._cell(x, y)
        return np.where(self.inside(x, y), self.surface[i, j], 99.0)

    def ground(self, x, y):
        i, j = self._cell(x, y)
        return self.terrain[i, j]

    # ---- sensing --------------------------------------------------------------
    def lidar(self, pos, noise=0.05):
        """3-D scan from true position pos=(x,y,z) in world coordinates.
        Returns (r, hit) of shape (len(AZ), len(EL)); r equals MAX_RANGE where nothing was hit."""
        x, y, z = pos
        ce, se = np.cos(EL), np.sin(EL)
        dx = np.cos(AZ)[:, None] * ce[None, :]
        dy = np.sin(AZ)[:, None] * ce[None, :]
        dz = np.broadcast_to(se[None, :], dx.shape)
        px = x + dx[..., None] * STEPS
        py = y + dy[..., None] * STEPS
        pz = z + dz[..., None] * STEPS
        s = self.surf(px, py)
        d = pz - s                                  # >0: above the surface
        solid = d <= 0
        hit = solid.any(axis=2)
        k = solid.argmax(axis=2)
        k0 = np.maximum(k - 1, 0)
        a = np.take_along_axis(d, k0[..., None], 2)[..., 0]
        b = np.take_along_axis(d, k[..., None], 2)[..., 0]
        frac = np.where(a > b, a / np.maximum(a - b, 1e-6), 1.0)
        frac = np.clip(frac, 0, 1)
        r = STEPS[k0] + frac * (STEPS[k] - STEPS[k0])
        r = np.where(k == 0, STEPS[0], r)
        r = r + np.where(hit, self.rng.normal(0, noise, r.shape), 0.0)
        r = np.where(hit, np.clip(r, 0.2, MAX_RANGE), MAX_RANGE)
        return r, hit

    # ---- radio geometry ---------------------------------------------------------
    def obstruction(self, a, b, n=48):
        """Return (h, d1, d2): the height by which the surface rises above the straight
        line a->b at its worst point, and the distances from that point to each end.
        h < 0 means the line is clear by that much."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.linspace(0.02, 0.98, n)
        px = a[0] + (b[0] - a[0]) * t
        py = a[1] + (b[1] - a[1]) * t
        pz = a[2] + (b[2] - a[2]) * t
        over = self.surf(px, py) - pz
        k = int(np.argmax(over))
        L = float(np.linalg.norm(b - a))
        return float(over[k]), t[k] * L, (1 - t[k]) * L

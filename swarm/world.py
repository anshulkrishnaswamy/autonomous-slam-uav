"""Simulated environment. Ground truth lives here and is only read by the
sensor model and by the metrics code, never by the drone logic."""
import numpy as np

RES = 0.5          # metres per cell
W, H = 100, 70     # cells -> 50 m x 35 m
MAX_RANGE = 9.0
GW, GH = 160, 120   # drone/map grids: 80 m x 60 m, larger than the world so any start offset fits


def build_world():
    g = np.zeros((H, W), dtype=bool)
    g[0, :] = g[-1, :] = True
    g[:, 0] = g[:, -1] = True

    def wall(x0, y0, x1, y1):
        g[y0:y1 + 1, x0:x1 + 1] = True

    # three rooms and a corridor, doors left open
    wall(30, 0, 31, 24); wall(30, 32, 31, 69)        # vertical wall with door
    wall(62, 0, 63, 40); wall(62, 48, 63, 69)        # second vertical wall
    wall(0, 35, 22, 36); wall(28, 35, 30, 36)        # west room divider
    wall(40, 20, 52, 21); wall(40, 44, 55, 45)       # obstacles in the middle
    wall(75, 18, 76, 52); wall(84, 10, 85, 30)       # east room clutter
    wall(10, 12, 14, 16); wall(15, 50, 19, 54)       # pillars
    return g


class World:
    def __init__(self, seed=0):
        self.grid = build_world()
        self.rng = np.random.default_rng(seed)

    def occupied_xy(self, x, y):
        i, j = int(y / RES), int(x / RES)
        if i < 0 or j < 0 or i >= H or j >= W:
            return True
        return bool(self.grid[i, j])

    def lidar(self, x, y, n=48, noise=0.05):
        """Return (angles, ranges, hit). Ranges equal MAX_RANGE where no hit."""
        ang = np.linspace(-np.pi, np.pi, n, endpoint=False)
        steps = np.arange(0.2, MAX_RANGE, 0.2)
        px = x + np.cos(ang)[:, None] * steps[None, :]
        py = y + np.sin(ang)[:, None] * steps[None, :]
        ci = np.clip((py / RES).astype(int), 0, H - 1)
        cj = np.clip((px / RES).astype(int), 0, W - 1)
        out = (px < 0) | (py < 0) | (px >= W * RES) | (py >= H * RES)
        occ = self.grid[ci, cj] | out
        hit = occ.any(axis=1)
        first = np.where(hit, occ.argmax(axis=1), len(steps) - 1)
        r = steps[first].copy()
        r[hit] += self.rng.normal(0, noise, hit.sum())
        r[~hit] = MAX_RANGE
        return ang, np.clip(r, 0.2, MAX_RANGE), hit

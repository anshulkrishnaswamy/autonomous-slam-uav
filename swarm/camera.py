"""Camera model for the survey line of work.

A nadir/oblique camera on a single aircraft, replacing the ranging sensor the swarm uses. What the
survey cares about is what the camera sees and how well consecutive images overlap, so this module
carries field of view, sensor resolution, ground sample distance against altitude and tilt, ground
footprint, and a depth render of the scene from the camera's pose.

The render is a ray cast against the world's height field at a coarser resolution than the nominal
sensor (RENDER_W x RENDER_H rather than SENSOR_W x SENSOR_H). It stands in for the depth a stereo or
multi-view step would estimate from the images: the geometry it returns is what a matching step would
have to recover, but nothing here does image matching. See ASSUMPTIONS.md.
"""
import numpy as np
from .world import RES, W, H

SENSOR_W, SENSOR_H = 4000, 3000        # [ASSUMED] 12 MP, 4:3
FOV_H = np.deg2rad(63.0)               # [ASSUMED] horizontal field of view, about a 24 mm lens
FOV_V = 2.0 * np.arctan(np.tan(FOV_H / 2.0) * SENSOR_H / SENSOR_W)

RENDER_W, RENDER_H = 160, 120          # pixels actually ray cast per frame
PIXEL_BLOCK = SENSOR_W // RENDER_W     # one render pixel covers this many sensor pixels

FRAME_INTERVAL = 2.0                   # s between frames at most; frames are also spacing-triggered
DEPTH_NOISE = 0.004                    # m of range noise per metre of range, i.e. sigma = k*r


class Camera:
    def __init__(self, pitch_deg=0.0, yaw_deg=0.0):
        self.pitch = np.deg2rad(pitch_deg)     # 0 = nadir, positive tips the view forward
        self.yaw = np.deg2rad(yaw_deg)
        self.f_px = (SENSOR_W / 2.0) / np.tan(FOV_H / 2.0)

    # ---- geometry -------------------------------------------------------------------
    def gsd(self, altitude):
        """Ground sample distance (m per sensor pixel) for a level camera at this altitude."""
        return float(altitude / self.f_px)

    def footprint(self, altitude):
        """Ground footprint (along track, across track) in metres for a level camera."""
        hw = 2.0 * altitude * np.tan(FOV_H / 2.0)
        hh = 2.0 * altitude * np.tan(FOV_V / 2.0)
        return float(hh), float(hw)

    def axes(self):
        """Camera axes in world coordinates for this yaw/pitch: right, down-track, view direction."""
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        cp, sp = np.cos(self.pitch), np.sin(self.pitch)
        right = np.array([-sy, cy, 0.0])
        fwd = np.array([cy * sp, sy * sp, -cp])          # view direction (points down when pitch 0)
        down = np.cross(fwd, right)
        return right, down, fwd

    def ray_grid(self):
        """Unit ray directions in the camera frame, shape (RENDER_H, RENDER_W, 3)."""
        u = (np.arange(RENDER_W) + 0.5 - RENDER_W / 2.0) / RENDER_W * 2.0 * np.tan(FOV_H / 2.0)
        v = (np.arange(RENDER_H) + 0.5 - RENDER_H / 2.0) / RENDER_H * 2.0 * np.tan(FOV_V / 2.0)
        uu, vv = np.meshgrid(u, v)
        d = np.stack([uu, vv, np.ones_like(uu)], axis=-1)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


_RAY_CACHE = {}


def _rays(cam):
    key = (cam.pitch, cam.yaw)
    if key not in _RAY_CACHE:
        r, d, f = cam.axes()
        local = cam.ray_grid()
        world = (local[..., 0:1] * r + local[..., 1:2] * d + local[..., 2:3] * f)
        _RAY_CACHE[key] = world / np.linalg.norm(world, axis=-1, keepdims=True)
    return _RAY_CACHE[key]


MAX_DEPTH = 120.0
DEPTH_STEP = 1.5


def render_depth(world, pos, cam, steps=None, noise=True, rng=None):
    """Depth and hit mask of the world as seen from pos=(x,y,z) with this camera.
    Returns (depth (RENDER_H, RENDER_W), hit (RENDER_H, RENDER_W)); depth is the slant range in
    metres and is MAX_DEPTH where the ray leaves the world without hitting anything."""
    pos = np.asarray(pos, float)
    dirs = _rays(cam)
    if steps is None:
        steps = np.arange(1.0, MAX_DEPTH, DEPTH_STEP)
    px = pos[0] + dirs[..., 0:1] * steps
    py = pos[1] + dirs[..., 1:2] * steps
    pz = pos[2] + dirs[..., 2:3] * steps
    s = world.surf(px, py)
    # outside the world the surface lookup returns a sentinel of 99 m: a ray that leaves the site
    # hits nothing, so it must not count as a hit at its first step
    solid = ((pz - s) <= 0) & (s < 50.0)
    hit = solid.any(axis=2)
    k = solid.argmax(axis=2)
    k0 = np.maximum(k - 1, 0)
    a = np.take_along_axis(pz - s, k0[..., None], 2)[..., 0]
    b = np.take_along_axis(pz - s, k[..., None], 2)[..., 0]
    frac = np.clip(np.where(a > b, a / np.maximum(a - b, 1e-6), 1.0), 0.0, 1.0)
    depth = steps[k0] + frac * (steps[k] - steps[k0])
    depth = np.where(hit, np.clip(depth, 0.5, MAX_DEPTH), MAX_DEPTH)
    if noise and rng is not None:
        depth = np.where(hit, depth + rng.normal(0.0, DEPTH_NOISE * depth, depth.shape), depth)
    return depth.astype(np.float32), hit


def backproject(depth, hit, pos, cam):
    """World points for the hit pixels of one frame: shape (n, 3)."""
    dirs = _rays(cam)[hit]
    d = depth[hit][:, None]
    return np.asarray(pos, float)[None, :] + dirs * d


def frame_corners(pos, cam, altitude_agl):
    """Ground corners of this frame's footprint for overlap accounting (level-camera footprint)."""
    along, across = cam.footprint(altitude_agl)
    cy, sy = np.cos(cam.yaw), np.sin(cam.yaw)
    a = along / 2.0
    c = across / 2.0
    pts = []
    for s1, s2 in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        pts.append((pos[0] + s1 * a * cy - s2 * c * sy, pos[1] + s1 * a * sy + s2 * c * cy))
    return np.array(pts)

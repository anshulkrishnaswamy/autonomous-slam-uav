"""Headless renders of the reconstruction, for the write-up and the project page.

A small painter's-algorithm rasteriser: project the surface quads through a perspective camera, sort
back to front, shade each face by the angle between its normal and a light, and colour it by height.
Two modes matter: `tops_only` is the old height-field surface, `columns` adds the vertical faces the
column representation carries. Same camera, same site, so the pair can be compared directly.
"""
import os
import numpy as np
from PIL import Image, ImageDraw

SKY = (238, 240, 244)
LIGHT = np.array([-0.45, 0.35, 0.82])
LIGHT = LIGHT / np.linalg.norm(LIGHT)


def _camera(centre, az_deg, el_deg, dist, width, height, fov_deg=42.0):
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    eye = centre + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = centre - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    f = (height / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    return eye, right, up, fwd, f


def _project(pts, cam, width, height):
    eye, right, up, fwd, f = cam
    d = pts - eye
    z = d @ fwd
    x = d @ right
    y = d @ up
    z = np.where(z < 0.2, 0.2, z)
    return np.stack([width / 2.0 + f * x / z, height / 2.0 - f * y / z], axis=1), z


def _quads(rec, vertical=True, step=0.3):
    """Surface quads: horizontal from the cell tops, plus a vertical quad on every cell edge whose two
    tops differ by more than `step` when `vertical` is set."""
    g = rec["grid"]
    ni, nj = g["shape"]
    top = np.full((ni, nj), np.nan, np.float32)
    ii = g["index"] // nj
    jj = g["index"] % nj
    top[ii, jj] = g["height"]          # mean surface per column: no single-point spikes
    known = ~np.isnan(top)
    # 3x3 median of the tops: the reconstruction has single-cell spikes, and a spike next to its
    # neighbours emits a curtain of vertical faces that is an artefact, not a wall
    pad = np.pad(top, 1, constant_values=np.nan)
    stack = np.stack([pad[a:a + top.shape[0], b:b + top.shape[1]]
                      for a in range(3) for b in range(3)])
    with np.errstate(all="ignore"):
        med = np.nanmedian(stack, axis=0)
    top = np.where(known, med, top)
    measured = known.copy()
    # one pass of hole filling, for display only: the surface then reads as a model instead of a
    # scatter of cells. A filled cell never carries a vertical face, because the face would be an
    # artefact of the fill rather than of the geometry.
    pad = np.pad(top, 1, constant_values=np.nan)
    nb = np.nanmean(np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]]), axis=0)
    fill = ~known & ~np.isnan(nb)
    top[fill] = nb[fill]
    known = ~np.isnan(top)
    v = g["voxel"]
    xs = (np.arange(nj) + 0.5) * v
    ys = (np.arange(ni) + 0.5) * v
    out = []
    a = known[:-1, :-1] & known[1:, :-1] & known[:-1, 1:] & known[1:, 1:]
    for i, j in zip(*np.nonzero(a)):
        out.append(np.array([[xs[j] - v / 2, ys[i] - v / 2, top[i, j]],
                             [xs[j] + v / 2, ys[i] - v / 2, top[i, j]],
                             [xs[j] + v / 2, ys[i] + v / 2, top[i, j]],
                             [xs[j] - v / 2, ys[i] + v / 2, top[i, j]]]))
    if vertical:
        for di, dj in ((1, 0), (0, 1)):
            i0 = slice(0, ni - di); j0 = slice(0, nj - dj)
            i1 = slice(di, ni); j1 = slice(dj, nj)
            ok = measured[i0, j0] & measured[i1, j1]
            dz = np.abs(top[i1, j1] - top[i0, j0])
            # a wall face is a step, not a chasm: cap it so a noisy or unmeasured neighbour cannot
            # draw a curtain down the side of the model
            for i, j in zip(*np.nonzero(ok & (dz > max(step, 0.6)) & (dz < 8.0))):
                za, zb = float(top[i, j]), float(top[i + di, j + dj])
                if di:
                    x0 = xs[j] + v / 2
                    out.append(np.array([[x0, ys[i] - v / 2, za], [x0, ys[i] + v / 2, za],
                                         [x0, ys[i] + v / 2, zb], [x0, ys[i] - v / 2, zb]]))
                else:
                    y0 = ys[i] + v / 2
                    out.append(np.array([[xs[j] - v / 2, y0, za], [xs[j] + v / 2, y0, za],
                                         [xs[j] + v / 2, y0, zb], [xs[j] - v / 2, y0, zb]]))
    return out


def _shade(quad, zmin, zmax):
    n = np.cross(quad[1] - quad[0], quad[3] - quad[0])
    nn = np.linalg.norm(n)
    if nn < 1e-9:
        return (120, 120, 125)
    n = n / nn
    lam = 0.35 + 0.65 * abs(float(n @ LIGHT))
    h = float(np.clip((quad[:, 2].mean() - zmin) / max(zmax - zmin, 1e-6), 0.0, 1.0))
    base = np.array([90 + 110 * h, 130 + 60 * h, 190 - 60 * h])
    c = np.clip(base * lam, 0, 255)
    return tuple(int(v) for v in c)


def render_mesh(rec, path, az=235.0, el=28.0, dist=95.0, width=2400, height=1600,
                vertical=True, fov=42.0):
    quads = _quads(rec, vertical=vertical)
    zs = np.concatenate([q[:, 2] for q in quads])
    zmin, zmax = float(np.percentile(zs, 1)), float(np.percentile(zs, 99))
    centre = np.array([rec["grid"]["shape"][1] * rec["grid"]["voxel"] / 2,
                       rec["grid"]["shape"][0] * rec["grid"]["voxel"] / 2,
                       float(np.median(zs))])
    cam = _camera(centre, az, el, dist, width, height, fov)
    img = Image.new("RGB", (width, height), SKY)
    draw = ImageDraw.Draw(img)
    items = []
    for q in quads:
        p, z = _project(q, cam, width, height)
        items.append((float(z.mean()), p, _shade(q, zmin, zmax)))
    items.sort(key=lambda t: -t[0])
    for _, p, col in items:
        draw.polygon([(float(x), float(y)) for x, y in p], fill=col)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img.save(path, optimize=True)
    return dict(path=path, bytes=os.path.getsize(path), quads=len(quads), size=[width, height])


def render_points(rec, path, az=235.0, el=24.0, dist=95.0, width=2400, height=1600, dot=2, fov=42.0):
    pts = rec["points"]
    if len(pts) > 900000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 900000, replace=False)]
    zmin, zmax = float(np.percentile(pts[:, 2], 1)), float(np.percentile(pts[:, 2], 99))
    centre = np.array([rec["grid"]["shape"][1] * rec["grid"]["voxel"] / 2,
                       rec["grid"]["shape"][0] * rec["grid"]["voxel"] / 2,
                       float(np.median(pts[:, 2]))])
    cam = _camera(centre, az, el, dist, width, height, fov)
    p, z = _project(pts, cam, width, height)
    order = np.argsort(-z)
    img = Image.new("RGB", (width, height), SKY)
    draw = ImageDraw.Draw(img)
    h = np.clip((pts[:, 2] - zmin) / max(zmax - zmin, 1e-6), 0, 1)
    cols = np.stack([90 + 110 * h, 130 + 60 * h, 190 - 60 * h], axis=1)
    for k in order:
        x, y = float(p[k, 0]), float(p[k, 1])
        if 0 <= x < width and 0 <= y < height:
            draw.ellipse([x - dot, y - dot, x + dot, y + dot], fill=tuple(int(v) for v in cols[k]))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img.save(path, optimize=True)
    return dict(path=path, bytes=os.path.getsize(path), points=len(pts), size=[width, height])

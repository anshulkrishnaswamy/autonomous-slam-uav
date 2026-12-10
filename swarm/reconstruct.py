"""Reconstruction from the collected frames.

Collect first, reconstruct afterwards: this runs once the flight is over, on the stored frames and
their poses. For each frame every hit pixel is back-projected to a world point through the fused pose,
the points are accumulated in a provisional voxel grid, and the grid is turned into a surface.

What this is: depth-and-pose fusion. Every pixel already carries a range from the render, so this never
has to match pixels between frames to recover depth, and it never refines the poses. A real
photogrammetry pipeline would do multi-view stereo to get those depths and bundle adjustment to refine
the poses; this does neither. See ASSUMPTIONS.md.

What is real: the poses come from the sensor fusion in swarm/fusion.py (with visual odometry from
swarm/vision.py), the geometry comes from the camera model, and the surface is measured against ground
truth afterwards.
"""
import os
import numpy as np
from .camera import backproject, MAX_DEPTH
from .world import RES, W, H

VOX = 0.25                 # provisional reconstruction voxel (m)
MIN_POINTS = 3             # a voxel needs this many points to count as surface


def _yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def frame_points(fr, use_est=True):
    """World points for one frame: back-projected hit pixels through the pose we believe."""
    pos = fr["pos_est"] if use_est else fr["pos_true"]
    yaw = fr["yaw_est"] if use_est else fr["yaw_true"]
    cam = fr["cam"]
    # the camera is fixed to the airframe: its yaw is the airframe yaw, so re-aim it at the estimated
    # heading before back-projecting
    cam_est = type(cam)(pitch_deg=np.rad2deg(cam.pitch), yaw_deg=np.rad2deg(yaw))
    return backproject(fr["depth"], fr["hit"], pos, cam_est)


def reconstruct(frames, vox=VOX, use_est=True):
    """Fuse every frame into one point set and one surface grid. Returns a dict with the surface,
    the per-cell viewpoint count and the points."""
    pts_all = []
    views = np.zeros((int(H * RES) + 1, int(W * RES) + 1), np.int32)
    for fr in frames:
        p = frame_points(fr, use_est=use_est)
        if not len(p):
            continue
        pts_all.append(p)
        ci = np.floor(p[:, 1]).astype(int)
        cj = np.floor(p[:, 0]).astype(int)
        ok = (ci >= 0) & (ci < views.shape[0]) & (cj >= 0) & (cj < views.shape[1])
        np.add.at(views, (ci[ok], cj[ok]), 1)
    if not pts_all:
        return None
    pts = np.concatenate(pts_all)
    # provisional voxel grid: mean surface height per column and the point count
    ni, nj = int(H * RES / vox) + 2, int(W * RES / vox) + 2
    ci = np.clip((pts[:, 1] / vox).astype(int), 0, ni - 1)
    cj = np.clip((pts[:, 0] / vox).astype(int), 0, nj - 1)
    flat = ci * nj + cj
    order = np.argsort(flat)
    flat_s, z_s = flat[order], pts[order, 2]
    uniq, start, count = np.unique(flat_s, return_index=True, return_counts=True)
    zsum = np.add.reduceat(z_s, start)
    zmax = np.maximum.reduceat(z_s, start)
    zmin = np.minimum.reduceat(z_s, start)
    mean = zsum / count
    keep = count >= MIN_POINTS
    grid = dict(shape=(ni, nj), index=uniq[keep], count=count[keep], height=mean[keep],
                zmax=zmax[keep], zmin=zmin[keep], voxel=vox)
    return dict(points=pts, grid=grid, views=views, frames_used=len(pts_all))


def surface_error(rec, world, use_est=True, max_spread=1.5, min_views=5):
    """Compare the reconstructed surface with the world's true surface, per cell.

    Two numbers come back. The unfiltered one is every cell the reconstruction touched. The filtered
    one drops cells whose points span more than `max_spread` metres of height, which is what happens
    at a structure edge: a 0.25 m column then holds both ground and wall, and a height field cannot
    say that. Those cells are the whole of the long tail, and dropping them costs exactly the
    structure edges, so both numbers are reported."""
    g = rec["grid"]
    ni, nj = g["shape"]
    ii = g["index"] // nj
    jj = g["index"] % nj
    x = (jj + 0.5) * g["voxel"]
    y = (ii + 0.5) * g["voxel"]
    truth = world.surface[np.clip((y / RES).astype(int), 0, H - 1), np.clip((x / RES).astype(int), 0, W - 1)]
    err = g["zmax"] - truth          # the world truth is a top surface, so compare tops
    spread = g["zmax"] - g["height"]
    views = rec["views"][np.clip(y.astype(int), 0, rec["views"].shape[0] - 1),
                         np.clip(x.astype(int), 0, rec["views"].shape[1] - 1)]
    keep = (spread <= max_spread) & (views >= min_views)
    # the world carries a 30 m boundary wall on its edge, which nothing can see the top of;
    # compare only the site interior
    inside = (x > 1.0) & (x < W * RES - 1) & (y > 1.0) & (y < H * RES - 1)
    ae = np.abs(err)
    e_in = err[inside]
    a_in = ae[inside]
    out = dict(cells=int(inside.sum()), median_abs_m=round(float(np.median(a_in)), 2),
               rmse_m=round(float(np.sqrt(np.mean(e_in ** 2))), 2),
               p90_abs_m=round(float(np.percentile(a_in, 90)), 2))
    k = inside & keep
    out.update(cells_filtered=int(k.sum()),
               dropped_frac=round(float(1.0 - k.sum() / max(inside.sum(), 1)), 2),
               median_abs_filtered_m=round(float(np.median(ae[k])), 2) if k.any() else None,
               p90_abs_filtered_m=round(float(np.percentile(ae[k], 90)), 2) if k.any() else None,
               rmse_filtered_m=round(float(np.sqrt(np.mean(err[k] ** 2))), 2) if k.any() else None)
    return out


def edge_flat_split(rec, world, span_thresh=1.5):
    """Surface error split into flat ground and structure edges, for the column representation.

    A column at a structure edge holds two surfaces, ground at its bottom and structure at its top. The
    error for such a column is the distance from the truth to the nearer of the two, which is what the
    representation can actually claim; the height field could only offer its top."""
    g = rec["grid"]
    ni, nj = g["shape"]
    ii = g["index"] // nj
    jj = g["index"] % nj
    x = (jj + 0.5) * g["voxel"]
    y = (ii + 0.5) * g["voxel"]
    ti = np.clip((y / RES).astype(int), 0, H - 1)
    tj = np.clip((x / RES).astype(int), 0, W - 1)
    truth = world.surface[ti, tj]
    inside = (x > 1.0) & (x < W * RES - 1) & (y > 1.0) & (y < H * RES - 1)
    p = np.pad(world.surface, 1, mode="edge")
    grad = np.maximum.reduce([np.abs(p[:-2, 1:-1] - p[2:, 1:-1]), np.abs(p[1:-1, :-2] - p[1:-1, 2:])])
    edge = grad[ti, tj] > 1.5
    span = g["zmax"] - g["zmin"]
    top_err = np.abs(g["zmax"] - truth)
    near_err = np.minimum(np.abs(g["zmax"] - truth), np.abs(g["zmin"] - truth))
    out = {}
    for label, m in (("flat", inside & ~edge), ("edge", inside & edge)):
        if m.sum() < 10:
            out[label] = None
            continue
        out[label] = dict(cells=int(m.sum()),
                          top_p50=round(float(np.median(top_err[m])), 2),
                          top_p90=round(float(np.percentile(top_err[m], 90)), 2),
                          near_p50=round(float(np.median(near_err[m])), 2),
                          near_p90=round(float(np.percentile(near_err[m], 90)), 2))
    out["span_over_1p5_frac"] = round(float((span > span_thresh).mean()), 3)
    return out


def viewpoints(rec, cell=1.0):
    """How many frames saw each 1 m cell of the site: the multi-view count that accuracy depends on."""
    v = rec["views"][rec["views"] > 0].astype(float)
    return dict(cells=int(len(v)), mean=round(float(v.mean()), 1), median=float(np.median(v)),
                min=int(v.min()), max=int(v.max()))


def write_ply(path, pts, rgb=None):
    """Binary little-endian PLY point cloud."""
    pts = np.asarray(pts, np.float32)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(("element vertex %d\n" % len(pts)).encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        if rgb is not None:
            f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(b"end_header\n")
        if rgb is None:
            f.write(pts.astype("<f4").tobytes())
        else:
            rec = np.empty(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                            ("r", "u1"), ("g", "u1"), ("b", "u1")])
            rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
            rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
            f.write(rec.tobytes())
    return os.path.getsize(path)


def write_obj_columns(path, rec, step=0.3, max_faces=400000):
    """OBJ of the column representation: a top surface from the cell tops, plus a vertical quad on
    every cell edge whose two tops differ by more than `step`. That is what carries a wall face: the
    height field dropped those cells, this emits the face between the two levels instead."""
    g = rec["grid"]
    ni, nj = g["shape"]
    top = np.full((ni, nj), np.nan, np.float32)
    bot = np.full((ni, nj), np.nan, np.float32)
    ii = g["index"] // nj
    jj = g["index"] % nj
    top[ii, jj] = g["zmax"]
    bot[ii, jj] = g["zmin"]
    known = ~np.isnan(top)
    v = g["voxel"]
    verts = []
    faces = []

    def vid(i, j, z):
        verts.append((i * v, j * v, float(z)))
        return len(verts)

    hz = 0
    quads = 0
    a = known[:-1, :-1] & known[1:, :-1] & known[:-1, 1:] & known[1:, 1:]
    ii2, jj2 = np.nonzero(a)
    for i, j in zip(ii2, jj2):
        if quads >= max_faces:
            break
        v00 = vid(i, j, top[i, j]); v10 = vid(i + 1, j, top[i + 1, j])
        v11 = vid(i + 1, j + 1, top[i + 1, j + 1]); v01 = vid(i, j + 1, top[i, j + 1])
        faces.append((v00, v10, v11, v01)); quads += 1
    # vertical faces along each cell edge where the two tops differ
    for di, dj in ((1, 0), (0, 1)):
        i0 = slice(0, ni - di); j0 = slice(0, nj - dj)
        i1 = slice(di, ni); j1 = slice(dj, nj)
        ok = known[i0, j0] & known[i1, j1]
        dz = np.abs(top[i1, j1] - top[i0, j0])
        sel = ok & (dz > step)
        for i, j in zip(*np.nonzero(sel)):
            if hz >= max_faces:
                break
            za, zb = float(top[i, j]), float(top[i + di, j + dj])
            if di:
                p0 = vid(i + 1, j, za); p1 = vid(i + 1, j + 1, za)
                p2 = vid(i + 1, j + 1, zb); p3 = vid(i + 1, j, zb)
            else:
                p0 = vid(i, j + 1, za); p1 = vid(i + 1, j + 1, za)
                p2 = vid(i + 1, j + 1, zb); p3 = vid(i, j + 1, zb)
            faces.append((p0, p1, p2, p3)); hz += 1
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("# reconstructed surface, column representation: %d cells, %d vertical faces\n" % (int(known.sum()), hz))
        for x, y, z in verts:
            f.write("v %.3f %.3f %.3f\n" % (x, y, z))
        for q in faces:
            f.write("f %d %d %d %d\n" % q)
    return os.path.getsize(path), len(verts), len(faces), hz


def write_obj(path, rec, max_cells=400000):
    """Triangulated surface as OBJ: one quad per pair of neighbouring surface cells, emitted as two
    triangles, with shared vertices. This is the deliverable: a 3-D file of the reconstructed surface."""
    g = rec["grid"]
    ni, nj = g["shape"]
    h = np.full((ni, nj), np.nan, np.float32)
    ii = g["index"] // nj
    jj = g["index"] % nj
    h[ii, jj] = g["height"]
    known = ~np.isnan(h)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    nv = ni * nj
    vid = -np.ones((ni, nj), np.int64)
    idx = np.flatnonzero(known.ravel())
    vid.ravel()[idx] = np.arange(len(idx))
    v = g["voxel"]
    xs = (np.arange(nj) + 0.5) * v
    ys = (np.arange(ni) + 0.5) * v
    with open(path, "w") as f:
        f.write("# reconstructed surface, %d cells, voxel %.2f m\n" % (len(idx), v))
        for k in idx:
            i, j = divmod(int(k), nj)
            f.write("v %.3f %.3f %.3f\n" % (xs[j], ys[i], h[i, j]))
        quads = 0
        a = known[:-1, :-1] & known[1:, :-1] & known[:-1, 1:] & known[1:, 1:]
        ii2, jj2 = np.nonzero(a)
        for i, j in zip(ii2[:max_cells], jj2[:max_cells]):
            v00, v10, v11, v01 = vid[i, j], vid[i + 1, j], vid[i + 1, j + 1], vid[i, j + 1]
            f.write("f %d %d %d %d\n" % (v00 + 1, v10 + 1, v11 + 1, v01 + 1))
            quads += 1
    return os.path.getsize(path), int(len(idx)), int(quads)

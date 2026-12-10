"""Export the fused voxel map as a 3-D vector file.

  python3 export.py ply [ticks] [seed]   binary PLY point cloud (voxel centres)
  python3 export.py obj [ticks] [seed]   OBJ surface mesh of the exposed voxel faces

Both write into docs/ and print the wall-clock time to build the file and its size."""
import os
import sys
import time
import numpy as np
from swarm.sim import Sim
from swarm.slam import VOX


def run(ticks, seed):
    s = Sim(seed=seed)
    for _ in range(ticks):
        s.step()
    return s


def occupied_points(vox, origin):
    occ = np.argwhere(vox > 0)
    xyz = np.stack([origin[0] + (occ[:, 2] + 0.5) * VOX,
                    origin[1] + (occ[:, 1] + 0.5) * VOX,
                    origin[2] + (occ[:, 0] + 0.5) * VOX], 1)
    return occ, xyz


def write_ply(path, xyz):
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\ncomment voxel centres of a UAV occupancy map\n")
        f.write(("element vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n" % len(xyz)).encode())
        f.write(np.ascontiguousarray(xyz, dtype="<f4").tobytes())
    return os.path.getsize(path)


def write_obj(path, vox, origin):
    occ = np.argwhere(vox > 0)
    solid = np.zeros(vox.shape, bool)
    solid[occ[:, 0], occ[:, 1], occ[:, 2]] = True
    # faces: (normal, 4 corner offsets in (z, y, x) order)
    faces = [((1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
             ((-1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
             ((0, 1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
             ((0, -1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
             ((0, 0, 1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
             ((0, 0, -1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])]
    verts, quads = [], []
    index = {}
    shape = vox.shape
    for (dk, di, dj), corners in faces:
        nk, ni, nj = occ[:, 0] + dk, occ[:, 1] + di, occ[:, 2] + dj
        inside = (nk >= 0) & (nk < shape[0]) & (ni >= 0) & (ni < shape[1]) & (nj >= 0) & (nj < shape[2])
        exposed = np.ones(len(occ), bool)
        exposed[inside] = ~solid[nk[inside], ni[inside], nj[inside]]
        sel = occ[exposed]
        if not len(sel):
            continue
        cols = []
        for c in corners:
            pts = sel + np.array([c[0], c[1], c[2]])
            idx = np.empty(len(pts), np.int64)
            for n, p in enumerate(map(tuple, pts)):
                k = index.get(p)
                if k is None:
                    verts.append(p)
                    k = len(verts)
                    index[p] = k
                idx[n] = k
            cols.append(idx)
        quads.append(np.stack(cols, 1))
    with open(path, "w") as f:
        f.write("# voxel surface of the fused occupancy map\n")
        for (k, i, j) in verts:
            f.write("v %.3f %.3f %.3f\n" % (origin[0] + j * VOX, origin[1] + i * VOX, origin[2] + k * VOX))
        for q in quads:
            for row in q:
                f.write("f %d %d %d %d\n" % (row[0], row[1], row[2], row[3]))
    return os.path.getsize(path), len(verts), int(sum(len(q) for q in quads))


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "obj"
    ticks = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    t0 = time.time()
    s = run(ticks, seed)
    t_sim = time.time() - t0
    ro = s._ref_off()
    origin = (float(ro[0]), float(ro[1]), float(ro[2])) if ro is not None else (0.0, 0.0, 0.0)
    vox = s.gcs.fused_vox()
    occ, xyz = occupied_points(vox, origin)
    t1 = time.time()
    if kind == "ply":
        size = write_ply("docs/map.ply", xyz)
        print("PLY: %d points, %.2f MB, %.2f s to build and write" % (len(xyz), size / 1e6, time.time() - t1))
    else:
        size, nv, nq = write_obj("docs/map.obj", vox, origin)
        print("OBJ: %d vertices, %d quads, %.2f MB, %.2f s to build and write" % (nv, nq, size / 1e6, time.time() - t1))
    print("voxel %.2f m, %d ticks simulated in %.1f s, %d occupied voxels" % (VOX, ticks, t_sim, len(xyz)))

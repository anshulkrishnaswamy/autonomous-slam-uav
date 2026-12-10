"""Does a multi-pass survey reconstruct better than a single pass?

    python3 survey_passes.py                 # truth and IMU + GNSS, seeds 0 to 2, writes docs/pass_refine.json
    python3 survey_passes.py 0 1 truth       # chosen seeds and pose sources

Flights the full five-pass plan, then reconstructs the same frames six ways and scores each the same
way the results table is scored (near-surface error per cell, flat and edge split):

    single pass         the 25 m nadir pass on its own, the thing multi-pass has to beat
    two nadir           both nadir altitudes, pooled
    pooled              all five passes, every point in one grid: what the pipeline ships
    median fuse         a surface per pass, then the median across passes per cell
    aligned + pooled    per-pass rigid refinement (swarm/refine.py), then pooled
    aligned + median    per-pass rigid refinement, then the median fuse

It also measures whether a pass agrees with itself: each pass is split in time and its two halves are
aligned. A pass that needs metres of correction there is drifting inside the pass, which is what limits
a per-pass rigid correction. All of it is a simulated benchmark; see ASSUMPTIONS.md.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swarm import reconstruct, refine
from swarm.mission import standard_plan
from swarm.survey import Survey
from swarm.world import RES, W, H

VOX = reconstruct.VOX
NI, NJ = int(H * RES / VOX) + 2, int(W * RES / VOX) + 2
REFERENCE = "nadir-25m"


def grid_of(pts, min_pts=3):
    """Per-column surface from one point set: count, mean, top and bottom of each 0.25 m column."""
    ci = np.clip((pts[:, 1] / VOX).astype(int), 0, NI - 1)
    cj = np.clip((pts[:, 0] / VOX).astype(int), 0, NJ - 1)
    flat = ci * NJ + cj
    order = np.argsort(flat)
    f_s, z_s = flat[order], pts[order, 2]
    uniq, start, count = np.unique(f_s, return_index=True, return_counts=True)
    keep = count >= min_pts
    return dict(index=uniq[keep], count=count[keep],
                height=np.add.reduceat(z_s, start)[keep] / count[keep],
                zmax=np.maximum.reduceat(z_s, start)[keep],
                zmin=np.minimum.reduceat(z_s, start)[keep])


def as_record(grid):
    return dict(grid=dict(shape=(NI, NJ), index=grid["index"], count=grid["count"],
                          height=grid["height"], zmax=grid["zmax"], zmin=grid["zmin"], voxel=VOX),
                views=np.ones((NI, NJ), np.int32))


def union(grids):
    """Pool every pass's points into one column: the top is the highest point any pass put there."""
    flat = np.concatenate([g["index"] for g in grids])
    zmax = np.concatenate([g["zmax"] for g in grids])
    zmin = np.concatenate([g["zmin"] for g in grids])
    h = np.concatenate([g["height"] for g in grids])
    c = np.concatenate([g["count"] for g in grids])
    order = np.argsort(flat)
    uniq, start = np.unique(flat[order], return_index=True)
    cc = np.maximum.reduceat(c[order], start)
    return dict(index=uniq, count=cc, height=np.add.reduceat((h * c)[order], start) / cc,
                zmax=np.maximum.reduceat(zmax[order], start),
                zmin=np.minimum.reduceat(zmin[order], start))


def median_fuse(grids):
    """A surface per pass, then the median of the passes that saw each column. One bad pass cannot
    drag a column the way it does when every point is pooled."""
    flat = np.concatenate([g["index"] for g in grids])
    zmax = np.concatenate([g["zmax"] for g in grids])
    zmin = np.concatenate([g["zmin"] for g in grids])
    pid = np.concatenate([np.full(len(g["index"]), i) for i, g in enumerate(grids)])
    order = np.lexsort((pid, flat))
    flat_s, zm, zn = flat[order], zmax[order], zmin[order]
    uniq, start, count = np.unique(flat_s, return_index=True, return_counts=True)
    tops = np.empty(len(uniq))
    bots = np.empty(len(uniq))
    for k in range(len(uniq)):
        s0, n = start[k], count[k]
        tops[k] = np.median(zm[s0:s0 + n])
        bots[k] = np.median(zn[s0:s0 + n])
    return dict(index=uniq, count=count, height=(tops + bots) / 2.0, zmax=tops, zmin=bots)


def score(grid, world):
    sp = reconstruct.edge_flat_split(as_record(grid), world)
    out = dict(cells=sp["flat"]["cells"] + sp["edge"]["cells"])
    for lab in ("flat", "edge"):
        out[lab] = dict(cells=sp[lab]["cells"], p50=sp[lab]["near_p50"], p90=sp[lab]["near_p90"])
    return out


def run_one(pose_source, seed):
    plan = standard_plan()
    names = [p.name for p in plan]
    by_name = {p.name: p for p in plan}
    s = Survey(seed=seed, passes=[by_name[n] for n in names], pose_source=pose_source).run()
    world = s.world
    pp = refine.per_pass_points(s.frames)
    g = {n: grid_of(pp[n]) for n in names}
    tfs, report = refine.refine_passes(s.frames, REFERENCE)
    ga = {n: grid_of(refine.move(pp[n], tfs[n])) for n in names}
    variants = {
        "single pass": score(g[REFERENCE], world),
        "two nadir": score(union([g["nadir-25m"], g["nadir-40m"]]), world),
        "pooled": score(union([g[n] for n in names]), world),
        "median fuse": score(median_fuse([g[n] for n in names]), world),
        "aligned + pooled": score(union([ga[n] for n in names]), world),
        "aligned + median": score(median_fuse([ga[n] for n in names]), world),
    }
    halves = [h for h in (refine.half_split(s.frames, n) for n in names) if h]
    out = dict(pose_source=pose_source, seed=seed, frames=len(s.frames),
               pose_err_m=round(float(np.mean([np.hypot(*(f["pos_est"][:2] - f["pos_true"][:2]))
                                               for f in s.frames])), 2),
               variants=variants, transforms=report, half_split=halves)
    print("%-9s seed %d  pose %.2f m" % (pose_source, seed, out["pose_err_m"]))
    for k, v in variants.items():
        print("   %-18s flat %.2f / %.2f   edge %.2f / %.2f" % (k, v["flat"]["p50"], v["flat"]["p90"],
                                                                v["edge"]["p50"], v["edge"]["p90"]))
    print("   within-pass half split (m): %s" % ", ".join("%s %.1f" % (h["pass_name"], h["shift_m"]) for h in halves))
    return out


def main(argv):
    seeds = [0, 1, 2]
    sources = ["truth", "imu+gnss"]
    if len(argv) > 1:
        seeds = [int(a) for a in argv[1:] if a.isdigit()] or seeds
        sources = [a for a in argv[1:] if not a.isdigit()] or sources
    rows = []
    for ps in sources:
        for sd in seeds:
            rows.append(run_one(ps, sd))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "pass_refine.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(rows, f, indent=1)
    print("wrote %s (%d runs)" % (path, len(rows)))
    return rows


if __name__ == "__main__":
    main(sys.argv)

"""Collect, reconstruct, report: the survey pipeline end to end.

    python3 survey_run.py [dev|full] [seeds]

dev  is the tick count used while developing (one mission, one seed).
full is the run whose numbers go in the write-up (several seeds, every pose source).
"""
import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swarm.survey import Survey, POSE_SOURCES
from swarm import reconstruct


def one(seed=0, pose_source="imu+gnss+vo", max_ticks=1200):
    t0 = time.time()
    s = Survey(seed=seed, pose_source=pose_source).run(max_ticks)
    t_collect = time.time() - t0
    rep = s.collect_report()
    t1 = time.time()
    rec = reconstruct.reconstruct(s.frames, use_est=(pose_source != "truth"))
    t_rec = time.time() - t1
    out = dict(seed=seed, pose_source=pose_source, collect_s=round(t_collect, 1),
               reconstruct_s=round(t_rec, 1), collect=rep)
    if rec is not None:
        out["surface"] = reconstruct.surface_error(rec, s.world)
        out["views"] = reconstruct.viewpoints(rec)
        out["points"] = int(len(rec["points"]))
    return out, s, rec


def export_mesh(seed=0, pose_source="truth", out="docs/survey_mesh.obj"):
    """Fly one mission, reconstruct it and write the column mesh. This is the exported 3-D file."""
    out_rec, s, rec = one(seed=seed, pose_source=pose_source)
    size, nv, nf, nz = reconstruct.write_obj_columns(out, rec)
    print("wrote %s: %.2f MB, %d vertices, %d faces (%d vertical)" % (out, size / 1e6, nv, nf, nz))
    return size, nv, nf, nz


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    if mode == "export":
        export_mesh()
        return
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rows = []
    for src in POSE_SOURCES:
        for seed in range(seeds):
            out, s, rec = one(seed=seed, pose_source=src)
            rows.append(out)
            c, sf, vw = out["collect"], out.get("surface", {}), out.get("views", {})
            print("%-12s seed %d | %3d frames %4d ticks | pose %.2f (max %.2f) | surf p50 %.2f p90 %.2f | "
                  "filtered p50 %.2f p90 %.2f (drop %.2f) | %.0f s" % (
                      src, seed, c["frames"], c["ticks"],
                      (c["pose_err_m"] or {}).get("mean", -1), (c["pose_err_m"] or {}).get("max", -1),
                      sf.get("median_abs_m", -1), sf.get("p90_abs_m", -1),
                      sf.get("median_abs_filtered_m", -1), sf.get("p90_abs_filtered_m", -1),
                      sf.get("dropped_frac", -1), out["collect_s"] + out["reconstruct_s"]))
            if src == "imu+gnss+vo" and seed == 0 and rec is not None:
                t0 = time.time()
                size_ply = reconstruct.write_ply("/tmp/survey_map.ply", rec["points"])
                size_obj, nv, nq = reconstruct.write_obj("/tmp/survey_map.obj", rec)
                print("   wrote PLY %.2f MB, OBJ %.2f MB (%d verts, %d quads) in %.1f s" % (
                    size_ply / 1e6, size_obj / 1e6, nv, nq, time.time() - t0))
    os.makedirs("docs", exist_ok=True)
    with open("docs/survey_%s.json" % mode, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()

"""Run the swarm with no UI and print metrics: scan-matching SLAM vs dead reckoning."""
import sys
import numpy as np
from swarm.sim import Sim


def run(slam, ticks, seed):
    s = Sim(seed=seed, slam=slam)
    for _ in range(ticks):
        s.step()
    return s.metrics()


if __name__ == "__main__":
    ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    seeds = tuple(range(int(sys.argv[2]))) if len(sys.argv) > 2 else (0, 1, 2, 3)
    agg = {}
    for slam in (False, True):
        rows = [run(slam, ticks, sd) for sd in seeds]
        for sd, m in zip(seeds, rows):
            print(f"seed={sd} slam={slam!s:5} cov={m['coverage']:.3f} surf_iou={m['occupied_iou']:.3f} "
                  f"pose_err_mean={m['pose_err_mean_m']:.2f}m collisions={m['collisions']}")
        agg[slam] = rows
    for slam, rows in agg.items():
        c = [r['coverage'] for r in rows]
        print(f"SPREAD slam={slam!s:5} coverage min={min(c):.2f} max={max(c):.2f} std={np.std(c):.3f}")
        print(f"MEAN slam={slam!s:5} pose_err={np.mean([r['pose_err_mean_m'] for r in rows]):.2f}m "
              f"coverage={np.mean([r['coverage'] for r in rows]):.3f} surf_iou={np.mean([r['occupied_iou'] for r in rows]):.3f}")

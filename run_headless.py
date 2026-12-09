"""Headless runs. Usage: python3 run_headless.py TICKS NSEEDS [config ...]
Configs: dr (dead reckoning), slam (scan matching), loop (scan matching + loop closure),
add 'shared' to start all drones in one known frame (the old, optimistic setup)."""
import sys
import numpy as np
from swarm.sim import Sim

CONFIGS = {
    "dr":          dict(slam=False, loop=False),
    "slam":        dict(slam=True, loop=False),
    "loop":        dict(slam=True, loop=True),
    "slam-shared": dict(slam=True, loop=False, shared_frame=True),
}


def run(cfg, ticks, seed):
    s = Sim(seed=seed, **CONFIGS[cfg])
    for _ in range(ticks):
        s.step()
    return s.metrics()


if __name__ == "__main__":
    ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    cfgs = sys.argv[3:] or ["dr", "slam", "loop"]
    for cfg in cfgs:
        rows = [run(cfg, ticks, sd) for sd in range(n)]
        g = lambda k: [r[k] for r in rows]
        ae = [r["align_err_m"] for r in rows if r["align_err_m"] is not None]
        print(f"{cfg:12} ticks={ticks} seeds={n} pose_err={np.mean(g('pose_err_mean_m')):.2f}m "
              f"cov={np.mean(g('coverage')):.3f} (min {min(g('coverage')):.2f} max {max(g('coverage')):.2f} std {np.std(g('coverage')):.3f}) "
              f"iou={np.mean(g('occupied_iou')):.3f} align_err={np.mean(ae) if ae else float('nan'):.2f}m "
              f"aligned={np.mean(g('aligned_drones')):.1f}/3 closures={np.mean(g('loop_closures')):.1f} coll={sum(g('collisions'))}", flush=True)

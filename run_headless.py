"""Headless runs. Usage: python3 run_headless.py TICKS NSEEDS [config ...]
Configs: dr (dead reckoning), slam (scan matching), loop (scan matching + loop closure),
loop-kin (loop, but kinematic movement instead of the flight controller),
loop-nowind (loop, controller without wind), loop-nolos (loop, radio ignores terrain),
loop-flat (loop, flat terrain: obstacles keep their heights), slam-shared (all drones in one known frame)."""
import sys
import numpy as np
from swarm.sim import Sim

CONFIGS = {
    "dr":          dict(slam=False, loop=False),
    "slam":        dict(slam=True, loop=False),
    "loop":        dict(slam=True, loop=True),
    "loop-kin":    dict(slam=True, loop=True, kinematic=True),
    "loop-nowind": dict(slam=True, loop=True, wind=False),
    "loop-nolos":  dict(slam=True, loop=True, los=False),
    "loop-flat":   dict(slam=True, loop=True, terrain=False),
    "slam-shared": dict(slam=True, loop=False, shared_frame=True),
}


def run(cfg, ticks, seed):
    s = Sim(seed=seed, **CONFIGS[cfg])
    for _ in range(ticks):
        s.step()
    m = s.metrics()
    m["ctl"] = s.control_stats()
    return m


def summarise(cfg, ticks, rows):
    def mean(f):
        v = [f(r) for r in rows if f(r) is not None]
        return float(np.mean(v)) if v else float("nan")
    cov = [r["coverage"] for r in rows]
    return (f"{cfg:12} ticks={ticks} seeds={len(rows)} "
            f"pose_xy={mean(lambda r: r['pose_err_mean_m']):.2f}m pose_z={mean(lambda r: r['pose_err_z_mean_m']):.2f}m "
            f"cov={np.mean(cov):.2f} ({min(cov):.2f}-{max(cov):.2f}) elev_rmse={mean(lambda r: r['elev_rmse_m']):.2f}m "
            f"med_abs={mean(lambda r: r['elev_med_abs_m']):.2f}m low={mean(lambda r: r['elev_rmse_low_m']):.2f}m iou={mean(lambda r: r['obstacle_iou']):.3f} "
            f"align_xy={mean(lambda r: r['align_err_m']):.2f}m align_z={mean(lambda r: r['align_z_err_m']):.2f}m "
            f"closures={mean(lambda r: r['loop_closures']):.1f} coll={sum(r['collisions'] for r in rows)} | "
            f"xtrack_est={mean(lambda r: r['ctl']['xt_est_rms']):.2f}m xtrack_true={mean(lambda r: r['ctl']['xt_true_rms']):.2f}m "
            f"slam_rms={mean(lambda r: r['ctl']['slam_xy_rms']):.2f}m speed={mean(lambda r: r['ctl']['speed_mean']):.2f}m/s | "
            f"e2e={mean(lambda r: r['mesh']['e2e_delivery']):.2f} state={mean(lambda r: r['mesh']['state_delivery']):.2f} "
            f"cells={mean(lambda r: r['mesh']['cells_delivery']):.2f} lat={mean(lambda r: r['mesh']['lat_mean_ms']):.0f}/{mean(lambda r: r['mesh']['lat_p95_ms']):.0f}ms "
            f"bytes/tick={mean(lambda r: r['mesh']['bytes_per_tick']):.0f} airtime={mean(lambda r: r['mesh']['airtime_util']):.2f}")


if __name__ == "__main__":
    ticks = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    cfgs = sys.argv[3:] or ["dr", "slam", "loop"]
    for cfg in cfgs:
        print(summarise(cfg, ticks, [run(cfg, ticks, sd) for sd in range(n)]), flush=True)

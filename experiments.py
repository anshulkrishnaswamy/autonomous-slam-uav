"""Controller and radio characterisation, independent of the swarm. Usage: python3 experiments.py"""
import numpy as np
from swarm.dynamics import step_response, waypoint_track
from swarm.world import World
from swarm.mesh import Mesh, frame_success, FRAME, TRIES


def comms_profile(seed=0):
    """Chance that a state packet (about 200 B) and a map delta (about 4 KB) get through one hop,
    as a function of distance, in open air versus with the real terrain between the radios (drones 5 m
    above ground). Averaged over many random placements at each distance."""
    w = World(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for dist in (10, 20, 30, 40):
        res = {"open": [], "terrain": [], "diff_db": []}
        for _ in range(300):
            x, y = rng.uniform(3, 47), rng.uniform(3, 32)
            a = rng.uniform(0, 2 * np.pi)
            x2, y2 = x + dist * np.cos(a), y + dist * np.sin(a)
            if not (1 < x2 < 49 and 1 < y2 < 34):
                continue
            za, zb = w.ground(x, y) + 5, w.ground(x2, y2) + 5
            for los in (False, True):
                m = Mesh(1, w, los=los)
                m.register("a", (x, y, za)); m.register("b", (x2, y2, zb))
                m.shadow[("a", "b")] = 0.0
                l = m.budget("a", "b")
                p = frame_success(l["snr"])
                res["terrain" if los else "open"].append((p ** 2, p ** 40))
                if los:
                    res["diff_db"].append(l["diff"])
        o, t = np.array(res["open"]), np.array(res["terrain"])
        rows.append((dist, len(o), o[:, 0].mean(), t[:, 0].mean(), o[:, 1].mean(), t[:, 1].mean(), np.mean(res["diff_db"]),
                     float(np.mean(np.array(res["diff_db"]) > 3))))
    return rows


if __name__ == "__main__":
    print("== step response, 8 m step on x (perfect state feedback)")
    for wind in (False, True):
        r = step_response(wind=wind, seed=3); r.pop("trace"); print(f"wind={wind}:", r)
    r = step_response(step=2.0); r.pop("trace"); print("2 m step:", r)
    print("== square waypoint track, 16 m side, 2.5 m lookahead")
    for wind, en in ((False, 0.0), (True, 0.0), (True, 0.05)):
        runs = [waypoint_track(wind=wind, seed=s, est_noise=en) for s in range(5)]
        print(f"wind={wind} est_random_walk={en}: rms xtrack {np.mean([r['rms_xtrack_m'] for r in runs]):.2f} m, "
              f"max {np.max([r['max_xtrack_m'] for r in runs]):.2f} m, lap {[r['lap_s'] for r in runs]} s")
    print("== one-hop delivery vs distance, drones 5 m above ground (300 random placements each)")
    print("dist  n   state(200B) open/terrain   map delta(4KB) open/terrain   mean diffraction dB   share of links with >3 dB")
    for d, n, so, st, mo, mt, dd, sh in comms_profile():
        print(f"{d:3d} {n:4d}   {so:.2f} / {st:.2f}                {mo:.2f} / {mt:.2f}                {dd:5.1f}                 {sh:.2f}")

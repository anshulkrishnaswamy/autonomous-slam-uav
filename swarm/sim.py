import numpy as np
from .world import World, W, H, RES
from .mesh import Mesh
from .drone import Drone
from .gcs import GCS

STARTS = [(4.0, 6.0), (4.0, 10.0), (9.0, 4.0)]


class Sim:
    def __init__(self, n=3, seed=0, slam=True):
        self.world = World(seed)
        self.mesh = Mesh(seed + 1)
        self.gcs = GCS(self.mesh, (2.0, 2.0))
        self.drones = [Drone(f"d{i}", STARTS[i % len(STARTS)], self.world, self.mesh, seed + 10 + i, slam)
                       for i in range(n)]
        self.t = 0

    def step(self):
        self.t += 1
        for d in self.drones:
            d.step(self.t)
        self.mesh.step()
        self.gcs.step(self.t)

    # ---- metrics, all computed against simulator ground truth -------------
    def metrics(self):
        f = self.gcs.fused()
        truth = self.world.grid
        known = np.abs(f) > 0.01
        free_truth = ~truth
        coverage = float((known & free_truth).sum() / free_truth.sum())
        # Compare against wall surface cells (occupied cells touching free space):
        # a lidar only sees the near face of a 1 m wall, so the full wall is not observable.
        pad = np.pad(~truth, 1, constant_values=False)
        surface = truth & (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:])
        occ_est, occ_true = f > 0.5, surface
        iou = float((occ_est & occ_true).sum() / max(1, (occ_est | occ_true).sum()))
        err = [float(np.hypot(*(d.est - d.true))) for d in self.drones]
        st = self.mesh.stats
        return dict(t=self.t, coverage=round(coverage, 3), occupied_iou=round(iou, 3),
                    pose_err_m=[round(e, 2) for e in err], pose_err_mean_m=round(float(np.mean(err)), 2),
                    collisions=sum(d.collisions for d in self.drones),
                    mesh=dict(st, delivery_ratio=round(st["delivered"] / max(1, st["sent"] - st["dropped"]), 3)))

    def state(self, include_truth=False):
        f = self.gcs.fused()
        cells = [[int(k), int(round(v * 10))] for k, v in
                 zip(np.flatnonzero(np.abs(f.ravel()) > 0.01), f.ravel()[np.abs(f.ravel()) > 0.01])]
        out = dict(t=self.t, w=W, h=H, res=RES, cells=cells,
                   gcs=list(self.gcs.pos),
                   drones=[dict(id=d.id, est=[round(float(d.est[0]), 2), round(float(d.est[1]), 2)],
                                trail=[[round(float(p[0]), 1), round(float(p[1]), 1)] for p in d.trail[-60:]],
                                target=d.target, batt=round(float(d.battery), 1),
                                tasked=d.goal is not None,
                                track_age=(self.t - self.gcs.tracks[d.id]["rx"]) if d.id in self.gcs.tracks else None,
                                reported=self.gcs.tracks.get(d.id, {}).get("pose"))
                           for d in self.drones],
                   links=self.mesh.links(), metrics=self.metrics(),
                   pending=list(self.gcs.pending))
        if include_truth:
            out["truth"] = [int(k) for k in np.flatnonzero(self.world.grid.ravel())]
            for dd, d in zip(out["drones"], self.drones):
                dd["true"] = [round(float(d.true[0]), 2), round(float(d.true[1]), 2)]
        return out

import numpy as np
from .world import World, GW, GH, RES
from .mesh import Mesh
from .drone import Drone
from .gcs import GCS

STARTS = [(4.0, 6.0), (4.0, 10.0), (9.0, 4.0)]
# Each drone's own frame is the world frame shifted by an offset it does not know.
# Offsets are not multiples of the cell size on purpose.
OFFSETS = [(11.3, 8.1), (7.9, 10.7), (13.6, 6.4)]


class Sim:
    def __init__(self, n=3, seed=0, slam=True, loop=True, shared_frame=False):
        self.world = World(seed)
        self.mesh = Mesh(seed + 1)
        self.gcs = GCS(self.mesh, (2.0, 2.0))
        rng = np.random.default_rng(seed + 99)
        self.offsets = []
        for i in range(n):
            o = (0.0, 0.0) if shared_frame else tuple(np.array(OFFSETS[i % 3]) + rng.uniform(-1.5, 1.5, 2))
            self.offsets.append(o)
        self.drones = [Drone(f"d{i}", STARTS[i % 3], self.world, self.mesh, seed + 10 + i, slam, loop, self.offsets[i])
                       for i in range(n)]
        self.t = 0

    def step(self):
        self.t += 1
        for d in self.drones:
            d.step(self.t)
        self.mesh.step()
        self.gcs.step(self.t)

    def _ref_off(self):
        if self.gcs.ref is None:
            return None
        return np.array(self.offsets[[d.id for d in self.drones].index(self.gcs.ref)])

    def _truth_in_ref(self, off):
        """Ground-truth walls drawn in the reference frame (display and metrics only)."""
        t = np.zeros((GH, GW), bool)
        oi, oj = int(round(off[1] / RES)), int(round(off[0] / RES))
        h, w = self.world.grid.shape
        t[oi:oi + h, oj:oj + w] = self.world.grid
        return t

    def metrics(self):
        st = self.mesh.stats
        err = [float(np.hypot(*(d.est - (d.true + d.off)))) for d in self.drones]
        out = dict(t=self.t, pose_err_m=[round(e, 2) for e in err], pose_err_mean_m=round(float(np.mean(err)), 2),
                   collisions=sum(d.collisions for d in self.drones),
                   loop_closures=sum(d.closures for d in self.drones),
                   mesh=dict(st, delivery_ratio=round(st["delivered"] / max(1, st["sent"] - st["dropped"]), 3)))
        ro = self._ref_off()
        aligned = {s: T for s, T in self.gcs.T.items()}
        out["aligned_drones"] = len(aligned)
        if ro is None:
            out.update(coverage=0.0, occupied_iou=0.0, align_err_m=None)
            return out
        f = self.gcs.fused()
        truth = self._truth_in_ref(ro)
        known = np.abs(f) > 0.01
        wall = self.world.grid
        inb = np.zeros_like(truth); oi, oj = int(round(ro[1] / RES)), int(round(ro[0] / RES))
        inb[oi:oi + wall.shape[0], oj:oj + wall.shape[1]] = True
        free_truth = inb & ~truth
        out["coverage"] = round(float((known & free_truth).sum() / free_truth.sum()), 3)
        pad = np.pad(~truth & inb, 1, constant_values=False)
        surface = truth & (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:])
        occ = f > 0.5
        out["occupied_iou"] = round(float((occ & surface).sum() / max(1, (occ | surface).sum())), 3)
        ae = []
        for d, o in zip(self.drones, self.offsets):
            T = aligned.get(d.id)
            if T is not None and d.id != self.gcs.ref:
                true_shift = ro - np.array(o)
                ae.append(float(np.hypot(T[1] * RES - true_shift[0], T[0] * RES - true_shift[1])))
        out["align_err_m"] = round(float(np.mean(ae)), 2) if ae else None
        return out

    def state(self, include_truth=False):
        ro = self._ref_off()
        f = self.gcs.fused()
        idx = np.flatnonzero(np.abs(f.ravel()) > 0.01)
        cells = [[int(k), int(round(float(f.ravel()[k]) * 10))] for k in idx]
        ds = []
        for d in self.drones:
            tr = self.gcs.tracks.get(d.id)
            rep = self.gcs.to_ref(d.id, tr["pose"]) if tr else None
            trail = []
            if rep is not None:
                trail = [self.gcs.to_ref(d.id, p) for p in d.trail[-60:]]
            tg = self.gcs.to_ref(d.id, d.target) if (d.target is not None and rep is not None) else None
            dd = dict(id=d.id, reported=rep, aligned=rep is not None, trail=[[round(p[0], 1), round(p[1], 1)] for p in trail],
                      target=tg, batt=round(float(d.battery), 1), tasked=d.goal is not None,
                      track_age=(self.t - tr["rx"]) if tr else None)
            if include_truth and ro is not None:
                dd["true"] = [round(float(d.true[0] + ro[0]), 2), round(float(d.true[1] + ro[1]), 2)]
            ds.append(dd)
        # Operator and link positions use simulator geometry shifted into the reference frame.
        links, gcs_xy = [], list(self.gcs.pos)
        if ro is not None:
            gcs_xy = [self.gcs.pos[0] + ro[0], self.gcs.pos[1] + ro[1]]
            links = [[a, b, p] for a, b, p in self.mesh.links()]
        out = dict(t=self.t, w=GW, h=GH, res=RES, cells=cells, gcs=gcs_xy, drones=ds,
                   links=links, link_pos=self._link_pos(ro), metrics=self.metrics(), pending=list(self.gcs.pending),
                   ref=self.gcs.ref)
        if include_truth and ro is not None:
            out["truth"] = [int(k) for k in np.flatnonzero(self._truth_in_ref(ro).ravel())]
        return out

    def _link_pos(self, ro):
        if ro is None:
            return {}
        return {k: [v[0] + ro[0], v[1] + ro[1]] for k, v in self.mesh.pos.items()}

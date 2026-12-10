import numpy as np
from .world import World, GW, GH, RES, CEIL
from .mesh import Mesh
from .drone import Drone
from .gcs import GCS
from .slam import relief_of

STARTS = [(4.0, 6.0), (4.0, 10.0), (9.0, 4.0)]
# Each drone's own frame is the world frame shifted by an offset (x, y, z) it does not know.
# x/y offsets are not multiples of the cell size on purpose; z is an arbitrary barometer datum.
OFFSETS = [(11.3, 8.1, 0.0), (7.9, 10.7, 0.0), (13.6, 6.4, 0.0)]


class Sim:
    def __init__(self, n=3, seed=0, slam=True, loop=True, shared_frame=False, kinematic=False,
                 los=True, terrain=True, wind=True):
        self.world = World(seed, terrain=terrain)
        self.mesh = Mesh(seed + 1, self.world, los=los)
        gp = (2.0, 2.0, float(self.world.ground(2.0, 2.0)) + 2.0)
        self.gcs = GCS(self.mesh, gp)
        self.gcs.pos3 = gp
        rng = np.random.default_rng(seed + 99)
        self.offsets = []
        for i in range(n):
            o = (0.0, 0.0, 0.0) if shared_frame else tuple(np.array(OFFSETS[i % 3]) + np.array([*rng.uniform(-1.5, 1.5, 2), rng.uniform(-2.0, 2.0)]))
            self.offsets.append(o)
        self.drones = [Drone(f"d{i}", STARTS[i % 3], self.world, self.mesh, seed + 10 + i, slam, loop, self.offsets[i],
                             kinematic=kinematic, wind=wind) for i in range(n)]
        self.t = 0

    def step(self):
        self.t += 1
        self.mesh.refresh()
        for d in self.drones:
            d.step(self.t)
        for _ in range(10):
            self.mesh.step()
        self.gcs.step(self.t)

    def _ref_off(self):
        if self.gcs.ref is None:
            return None
        return np.array(self.offsets[[d.id for d in self.drones].index(self.gcs.ref)])

    def _inbox(self, ro):
        """Boolean mask of the world's footprint inside the reference frame's grid."""
        m = np.zeros((GH, GW), bool)
        oi, oj = int(round(ro[1] / RES)), int(round(ro[0] / RES))
        h, w = self.world.surface.shape
        m[oi:oi + h, oj:oj + w] = True
        return m, oi, oj

    def _world_in_ref(self, ro, arr):
        out = np.zeros((GH, GW), np.float32)
        oi, oj = int(round(ro[1] / RES)), int(round(ro[0] / RES))
        h, w = arr.shape
        out[oi:oi + h, oj:oj + w] = arr
        return out

    def metrics(self):
        mesh = self.mesh
        e = [d.est - (d.true + d.off) for d in self.drones]
        exy = [float(np.hypot(*v[:2])) for v in e]
        ez = [abs(float(v[2])) for v in e]
        out = dict(t=self.t, pose_err_m=[round(x, 2) for x in exy], pose_err_mean_m=round(float(np.mean(exy)), 2),
                   pose_err_z_mean_m=round(float(np.mean(ez)), 2),
                   collisions=sum(d.collisions for d in self.drones),
                   loop_closures=sum(d.closures for d in self.drones),
                   delta_vox_mean=round(sum(d.sent_vox for d in self.drones) / max(1, sum(d.sent_msgs for d in self.drones)), 1),
                   mesh=dict(mesh.stats, bytes_per_tick=round(mesh.stats["bytes"] / max(1, self.t)), **mesh.report()))
        ro = self._ref_off()
        out["aligned_drones"] = len(self.gcs.T)
        if ro is None:
            out.update(coverage=0.0, obstacle_iou=0.0, elev_med_abs_m=None, elev_rmse_m=None, elev_rmse_low_m=None, align_err_m=None, align_z_err_m=None)
            return out
        top, known = self.gcs.fused()
        known = known.astype(bool)          # fused() returns a uint8 count; masks must be bool
        inb, oi, oj = self._inbox(ro)
        out["coverage"] = round(float((known & inb).sum() / inb.sum()), 3)
        truth_top = self._world_in_ref(ro, self.world.surface) + ro[2]
        kk = known & inb
        cl = float(CEIL)            # tops above the flight ceiling cannot be measured: compare clipped heights
        err = (np.minimum(top, cl) - np.minimum(truth_top, cl))[kk]
        out["elev_rmse_m"] = round(float(np.sqrt(np.mean(err ** 2))), 2) if kk.any() else None
        out["elev_med_abs_m"] = round(float(np.median(np.abs(err))), 2) if kk.any() else None
        low = kk & (self._world_in_ref(ro, self.world.obsh) < 0.1)
        out["elev_rmse_low_m"] = round(float(np.sqrt(np.mean((np.minimum(top, cl) - np.minimum(truth_top, cl))[low] ** 2))), 2) if low.any() else None
        rel = relief_of(np.where(known, top, 0.0), known)
        occ = (rel > 1.5) & known
        tru = (self._world_in_ref(ro, self.world.obsh) > 1.5) & inb
        out["obstacle_iou"] = round(float((occ & tru).sum() / max(1, (occ | tru).sum())), 3)
        ae, aez = [], []
        for d, o in zip(self.drones, self.offsets):
            T = self.gcs.T.get(d.id)
            if T is not None and d.id != self.gcs.ref:
                ts = ro - np.array(o)
                ae.append(float(np.hypot(T[1] * RES - ts[0], T[0] * RES - ts[1])))
                aez.append(abs(T[2] - ts[2]))
        out["align_err_m"] = round(float(np.mean(ae)), 2) if ae else None
        out["align_z_err_m"] = round(float(np.mean(aez)), 2) if aez else None
        return out

    def control_stats(self, skip=20):
        """Cross-track and SLAM errors, pooled over drones (own frames). xt_est is what the controller
        can see (control error only); xt_true adds the SLAM error."""
        g = lambda k: np.concatenate([np.array(d.log[k][skip:]) for d in self.drones])
        rms = lambda a: float(np.sqrt(np.mean(a ** 2))) if len(a) else float("nan")
        return dict(xt_est_rms=rms(g("xt_est")), xt_true_rms=rms(g("xt_true")), slam_xy_rms=rms(g("slam_xy")),
                    slam_z_rms=rms(g("slam_z")), speed_mean=float(g("spd").mean()))

    def state(self, include_truth=False):
        ro = self._ref_off()
        top, known = self.gcs.fused()
        known = known.astype(bool)
        idx = np.flatnonzero(known.ravel())
        cells = [[int(k), int(round(float(top.ravel()[k]) * 10))] for k in idx]
        ds = []
        for d in self.drones:
            tr = self.gcs.tracks.get(d.id)
            rep = self.gcs.to_ref(d.id, tr["pose"]) if tr else None
            trail = [self.gcs.to_ref(d.id, p) for p in d.trail[-60:]] if rep is not None else []
            tg = self.gcs.to_ref(d.id, d.target) if (d.target is not None and rep is not None) else None
            dd = dict(id=d.id, reported=rep, aligned=rep is not None,
                      trail=[[round(p[0], 1), round(p[1], 1), round(p[2], 1)] for p in trail],
                      target=tg, batt=round(float(d.battery), 1), tasked=d.goal is not None,
                      track_age=(self.t - tr["rx"]) if tr else None)
            if include_truth and ro is not None:
                dd["true"] = [round(float(d.true[0] + ro[0]), 2), round(float(d.true[1] + ro[1]), 2), round(float(d.true[2] + ro[2]), 2)]
            ds.append(dd)
        links, gcs_xy = [], list(self.gcs.pos3)
        if ro is not None:
            gcs_xy = [self.gcs.pos3[0] + ro[0], self.gcs.pos3[1] + ro[1], self.gcs.pos3[2] + ro[2]]
            links = self.mesh.links()
        out = dict(t=self.t, w=GW, h=GH, res=RES, cells=cells, gcs=gcs_xy, drones=ds,
                   links=links, link_pos=self._link_pos(ro), metrics=self.metrics(), pending=list(self.gcs.pending),
                   ref=self.gcs.ref)
        if include_truth and ro is not None:
            inb, _, _ = self._inbox(ro)
            tt = self._world_in_ref(ro, self.world.surface) + ro[2]
            out["truth"] = [[int(k), int(round(float(tt.ravel()[k]) * 10))] for k in np.flatnonzero(inb.ravel())]
        return out

    def _link_pos(self, ro):
        if ro is None:
            return {}
        return {k: [v[0] + ro[0], v[1] + ro[1], v[2] + ro[2]] for k, v in self.mesh.pos.items()}

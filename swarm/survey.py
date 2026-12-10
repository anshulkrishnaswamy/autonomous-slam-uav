"""Single-aircraft survey: fly the planned passes, capture frames, carry a fused pose estimate.

This is the collection half of the pipeline. One aircraft, no swarm, no ranging sensor: the camera is
the survey instrument, and the pose comes from fusing what the aircraft actually carries - IMU, GNSS,
barometer and visual odometry from the imagery. Nothing is reconstructed while flying; the frames and
their poses are kept and handed to swarm/reconstruct.py.

The pose source is selectable so the same mission can be flown with each sensor set ablated:

  truth           ground truth poses: the ceiling, not an estimator
  imu             accelerometer and gyro only
  imu+gnss        plus a 1 Hz GNSS fix and the barometer
  imu+gnss+vo     plus visual odometry between overlapping frames (the full pipeline)
"""
import numpy as np
from .world import World, RES, W, H, CEIL
from .dynamics import Quad, DT
from .camera import Camera, render_depth, frame_corners, FRAME_INTERVAL, RENDER_W, RENDER_H
from .mission import standard_plan, SITE
from .fusion import Sensors, Fusion, GNSS_HZ
from . import vision

SUBSTEPS = 10                  # control steps per tick
TICK = DT * SUBSTEPS           # 0.5 s
CRUISE = 5.0                   # m/s along a strip [ASSUMED for a small survey aircraft]
ARRIVE_XY, ARRIVE_Z = 2.0, 1.2
POSE_SOURCES = ("truth", "imu", "imu+gnss", "imu+gnss+vo")


class Survey:
    def __init__(self, seed=0, passes=None, site=SITE, cruise=CRUISE, wind=True,
                 pose_source="imu+gnss+vo"):
        if pose_source not in POSE_SOURCES:
            raise ValueError("pose_source must be one of %s" % (POSE_SOURCES,))
        self.pose_source = pose_source
        self.world = World(seed)
        self.rng = np.random.default_rng(seed + 7)
        self.passes = passes if passes is not None else standard_plan(site)
        start = (3.0, 3.0, float(self.world.ground(3.0, 3.0)) + 1.5)
        self.quad = Quad(start, self.rng, wind=wind)
        self.sensors = Sensors(np.random.default_rng(seed + 31))
        self.fusion = Fusion(start, yaw0=0.0)
        self.est = np.array(start, float)
        self.yaw_est = 0.0
        self.cruise = cruise
        self.t = 0
        self.pi = 0
        self.wp = None
        self.wps = []
        self.wi = 0
        self.frames = []
        self.track = []
        self.pass_log = []
        self.vo_log = []
        self._next_gnss = 0.0
        self._next_wp()

    # ---- plan ----------------------------------------------------------------------
    def _next_wp(self):
        while self.pi < len(self.passes):
            p = self.passes[self.pi]
            if not self.wps:
                self.wps = p.waypoints()
                self.wi = 0
                self.pass_obj = p
                self.pass_log.append(dict(pass_name=p.name, started_tick=self.t, frames=0))
            if self.wi < len(self.wps):
                self.wp = np.array(self.wps[self.wi], float)
                return
            self.pi += 1
            self.wps = []
        self.wp = None

    @property
    def done(self):
        return self.wp is None

    # ---- one tick ------------------------------------------------------------------
    def step(self):
        self.t += 1
        if self.wp is None:
            return
        yaw_prev = self.quad.yaw
        for _ in range(SUBSTEPS):
            sp = self.wp
            v_meas = self.quad.v + self.rng.normal(0, 0.04, 3)
            self.quad.step(sp, self.est, v_meas, vmax=self.cruise, yaw_cmd=self.pass_obj.cam.yaw)
            acc_meas, gyro = self.sensors.imu(self.quad.acc, (self.quad.yaw - yaw_prev) / DT, DT)
            self.fusion.predict(acc_meas, gyro, DT)
        self._geofence()
        self.track.append(self.quad.p.copy())
        # GNSS at 1 Hz, barometer every tick
        if self.t * TICK >= self._next_gnss:
            if self.pose_source in ("imu+gnss", "imu+gnss+vo"):
                self.fusion.update_gnss(self.sensors.gnss(self.quad.p))
            self._next_gnss += 1.0 / GNSS_HZ
        if self.pose_source in ("imu+gnss", "imu+gnss+vo"):
            self.fusion.update_baro(self.sensors.baro(self.quad.p[2]))
        self._set_estimate()
        # waypoint bookkeeping on the estimate the controller actually has
        dxy = float(np.hypot(*(self.wp[:2] - self.est[:2])))
        dz = float(abs(self.wp[2] - self.est[2]))
        if dxy < ARRIVE_XY and dz < ARRIVE_Z:
            self.wi += 1
            self._next_wp()
        self._maybe_capture()

    def _geofence(self):
        """Keep the aircraft inside the world and above the surface; a survey that leaves the site is
        not a survey, and this stands in for the flight controller's own fence."""
        p = self.quad.p
        p[0] = float(np.clip(p[0], 1.0, W * RES - 1.0))
        p[1] = float(np.clip(p[1], 1.0, H * RES - 1.0))
        s = float(self.world.surf(p[0], p[1]))
        if p[2] < s + 1.0:
            p[2] = s + 1.0

    def _clamp_estimate(self):
        """A real flight controller fences its own estimate too; without this an IMU-only estimate
        runs away and the aircraft chases it out of the world."""
        self.fusion.x[0] = float(np.clip(self.fusion.x[0], 0.5, W * RES - 0.5))
        self.fusion.x[1] = float(np.clip(self.fusion.x[1], 0.5, H * RES - 0.5))
        self.fusion.x[2] = float(np.clip(self.fusion.x[2], 0.5, 60.0))
        self.fusion.x[3:6] = np.clip(self.fusion.x[3:6], -12.0, 12.0)

    def _set_estimate(self):
        self._clamp_estimate()
        if self.pose_source == "truth":
            self.est = self.quad.p.copy()
            self.yaw_est = float(self.quad.yaw)
        elif self.pose_source == "imu":
            self.est = self.fusion.pos
            self.yaw_est = float(self.fusion.yaw)
        else:
            self.est = self.fusion.pos
            self.yaw_est = float(self.fusion.yaw)

    # ---- frames --------------------------------------------------------------------
    def _maybe_capture(self):
        p = self.quad.p
        along = float(p[0] * np.cos(self.pass_obj.cam.yaw) + p[1] * np.sin(self.pass_obj.cam.yaw))
        prev = self.frames[-1] if self.frames else None
        if prev is None or prev["pass_name"] != self.pass_obj.name:
            fire = True
        else:
            fire = abs(along - prev["along"]) >= self.pass_obj.frame_spacing
            if not fire and (self.t - prev["tick"]) * TICK >= FRAME_INTERVAL:
                fire = True
        if not fire:
            return
        cam = self.pass_obj.cam
        depth, hit = render_depth(self.world, p, cam, noise=True, rng=self.rng)
        agl = max(float(p[2] - self.world.surf(p[0], p[1])), 1.0)
        img = vision.shading_image(depth, hit, p, cam)
        corners = vision.harris(img)
        desc = vision.describe(img, corners)
        fr = dict(pass_name=self.pass_obj.name, tick=self.t, along=along, cam=cam,
                  pos_est=self.est.copy(), pos_true=p.copy(), yaw_est=self.yaw_est,
                  yaw_true=float(self.quad.yaw), pitch=cam.pitch, agl=agl,
                  gsd=cam.gsd(agl), depth=depth, hit=hit, img=img,
                  corners=corners, desc=desc, corners_xy=corners.astype(float))
        self.frames.append(fr)
        self.pass_log[-1]["frames"] += 1
        if self.pose_source == "imu+gnss+vo" and prev is not None and prev["pass_name"] == fr["pass_name"]:
            self._visual_update(prev, fr)

    def _visual_update(self, fa, fb):
        """Visual odometry between two overlapping frames, scaled by the fused baseline."""
        pairs = vision.match(fa["desc"], fb["desc"])
        if len(pairs) < vision.MIN_MATCHES:
            self.vo_log.append(dict(ok=False, matches=int(len(pairs))))
            return
        res = vision.relative_pose(fa["corners_xy"][pairs[:, 0]], fb["corners_xy"][pairs[:, 1]])
        if res is None:
            self.vo_log.append(dict(ok=False, matches=int(len(pairs))))
            return
        # translation direction from the camera frame to world axes
        right, down, fwd = fa["cam"].axes()
        t_dir = res["t"][0] * right + res["t"][1] * down + res["t"][2] * fwd
        prior = fb["pos_est"][:2] - fa["pos_est"][:2]
        base = float(np.linalg.norm(prior))
        # A nadir view of a near-planar scene is close to a degenerate case for the eight-point
        # algorithm: the direction comes out right but its sign is a coin flip. The fused position
        # over the same interval resolves it, which is what GNSS-aided visual odometry does.
        if float(t_dir[:2] @ prior) < 0.0:
            t_dir = -t_dir
        disp = t_dir * base
        self.fusion.update_vo(disp, 0.0, 0.0)
        self.fusion.add_vo_yaw(vision.yaw_of(res["R"]))
        self.vo_log.append(dict(ok=True, matches=res["matches"], inliers=res["inliers"],
                                inlier_ratio=res["inlier_ratio"]))

    # ---- run -----------------------------------------------------------------------
    def run(self, max_ticks=4000):
        while not self.done and self.t < max_ticks:
            self.step()
        return self

    # ---- collection report ---------------------------------------------------------
    def collect_report(self):
        out = dict(ticks=self.t, flight_s=round(self.t * TICK, 1), frames=len(self.frames),
                   passes=[], gsd_mm=None, pose_err_m=None, vo=None)
        for pl in self.pass_log:
            fr = [f for f in self.frames if f["pass_name"] == pl["pass_name"]]
            if not fr:
                continue
            gsds = [f["gsd"] for f in fr]
            pobj = self._pass_obj(pl["pass_name"])
            ov = []
            for a, b in zip(fr[:-1], fr[1:]):
                d = float(np.hypot(*(b["pos_true"][:2] - a["pos_true"][:2])))
                ov.append(max(0.0, 1.0 - d / pobj.along))
            out["passes"].append(dict(pass_name=pl["pass_name"], frames=len(fr),
                                      gsd_mm_median=round(1000 * float(np.median(gsds)), 1),
                                      fwd_overlap_median=round(float(np.median(ov)), 2) if ov else None,
                                      altitude_agl_median=round(float(np.median([f["agl"] for f in fr])), 1),
                                      corners_median=int(np.median([f["corners_xy"].shape[0] for f in fr]))))
        if self.frames:
            gsds = [f["gsd"] for f in self.frames]
            out["gsd_mm"] = [round(1000 * min(gsds), 1), round(1000 * max(gsds), 1)]
            err = [float(np.hypot(*(f["pos_est"][:2] - f["pos_true"][:2]))) for f in self.frames]
            out["pose_err_m"] = dict(mean=round(float(np.mean(err)), 2), max=round(float(np.max(err)), 2))
        ok = [v for v in self.vo_log if v.get("ok")]
        if self.vo_log:
            out["vo"] = dict(attempts=len(self.vo_log), accepted=len(ok),
                             inlier_ratio_median=round(float(np.median([v["inlier_ratio"] for v in ok])), 2) if ok else None,
                             matches_median=int(np.median([v["matches"] for v in ok])) if ok else None)
        return out

    def _pass_obj(self, name):
        for p in self.passes:
            if p.name == name:
                return p
        raise KeyError(name)

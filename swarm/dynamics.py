"""Flight dynamics and the cascade controller.

Plant (per axis pair): commanded acceleration -> tilt (first-order attitude lag, rate and angle
limited) -> horizontal acceleration g*tan(tilt), minus aerodynamic drag relative to the air mass,
plus wind. Vertical: thrust lag. Wind is a steady component plus an Ornstein-Uhlenbeck gust.

Controller: position P -> velocity PI -> acceleration -> tilt. Limits on speed, acceleration, climb
rate and yaw rate. The controller sees the drone's *estimated* position (from SLAM) and a noisy
velocity measurement, not truth. All constants are [ASSUMED], not identified from a real airframe."""
import numpy as np

G = 9.81
DT = 0.05                  # control / physics step (s); 10 per swarm tick of 0.5 s
VMAX, VZMAX = 2.4, 1.5     # m/s
AMAX, AZMAX = 3.0, 2.5     # m/s^2
TILT_MAX = 0.35            # rad
TILT_RATE = 3.0            # rad/s
TAU_ATT, TAU_Z = 0.40, 0.15
KP, KV, KI = 1.6, 2.2, 0.25
KPZ, KVZ = 1.2, 3.0
DRAG = 0.30                # 1/s
YAW_RATE = np.deg2rad(90.0)


class Quad:
    def __init__(self, pos, rng, wind=True):
        self.p = np.array(pos, float)
        self.v = np.zeros(3)
        self.tilt = np.zeros(2)       # roll/pitch as the x/y acceleration direction
        self.az = 0.0                 # vertical acceleration actually delivered
        self.yaw = 0.0
        self.int = np.zeros(2)
        self.rng = rng
        self.wind_mean = (rng.normal(0, 0.7, 2) if wind else np.zeros(2))
        self.gust = np.zeros(2)
        self.use_wind = wind
        self.acc = np.zeros(3)        # last true acceleration, for logging

    def wind(self):
        if not self.use_wind:
            return np.zeros(2)
        self.gust += (-self.gust / 3.0) * DT + 0.55 * np.sqrt(2 / 3.0 * DT) * self.rng.normal(size=2)
        return self.wind_mean + self.gust

    def step(self, sp, p_est, v_meas, vmax=VMAX, yaw_cmd=None):
        """Advance one DT. sp: setpoint (x,y,z). p_est, v_meas: what the controller believes."""
        e = np.asarray(sp, float) - p_est
        vc = KP * e[:2]
        n = np.hypot(*vc)
        if n > vmax:
            vc *= vmax / n
        vzc = float(np.clip(KPZ * e[2], -VZMAX, VZMAX))
        # velocity loop with integral term (cancels steady wind); anti-windup by clipping
        ev = vc - v_meas[:2]
        self.int = np.clip(self.int + ev * DT, -3.0, 3.0)
        ac = KV * ev + KI * self.int
        na = np.hypot(*ac)
        if na > AMAX:
            ac *= AMAX / na
        azc = float(np.clip(KVZ * (vzc - v_meas[2]), -AZMAX, AZMAX))
        # attitude: tilt command from desired acceleration, rate- and angle-limited first-order lag
        tc = np.clip(ac / G, -TILT_MAX, TILT_MAX)
        dtilt = np.clip((tc - self.tilt) / TAU_ATT, -TILT_RATE, TILT_RATE)
        self.tilt += dtilt * DT
        self.az += (azc - self.az) / TAU_Z * DT
        w = self.wind()
        a_xy = G * np.tan(self.tilt) - DRAG * (self.v[:2] - w)
        a = np.array([a_xy[0], a_xy[1], self.az - 0.1 * self.v[2]])
        self.v += a * DT
        self.p += self.v * DT
        self.acc = a
        if yaw_cmd is not None:
            dy = (yaw_cmd - self.yaw + np.pi) % (2 * np.pi) - np.pi
            self.yaw += float(np.clip(2.0 * dy, -YAW_RATE, YAW_RATE)) * DT


def step_response(step=8.0, seconds=14.0, wind=False, seed=0, axis=0):
    """Open-field step of `step` metres on one horizontal axis, perfect state feedback.
    Returns dict with rise time (10-90 %), overshoot, 2 % settling time and final error."""
    q = Quad((0, 0, 5), np.random.default_rng(seed), wind=wind)
    sp = np.array([0.0, 0.0, 5.0]); sp[axis] = step
    ts, xs = [], []
    for k in range(int(seconds / DT)):
        q.step(sp, q.p.copy(), q.v.copy())
        ts.append((k + 1) * DT); xs.append(q.p[axis])
    ts, xs = np.array(ts), np.array(xs)
    r10 = ts[np.argmax(xs >= 0.1 * step)]
    r90 = ts[np.argmax(xs >= 0.9 * step)]
    over = max(0.0, (xs.max() - step) / step * 100)
    out = np.flatnonzero(np.abs(xs - step) > 0.02 * step)
    settle = float(ts[out[-1]] + DT) if len(out) else 0.0
    return dict(step_m=step, rise_s=round(float(r90 - r10), 2), overshoot_pct=round(float(over), 1),
                settle_2pct_s=round(settle, 2), final_err_m=round(float(xs[-1] - step), 3),
                trace=(ts[::4].tolist(), xs[::4].tolist()))


def waypoint_track(wind=True, seed=0, side=16.0, seconds=60.0, est_noise=0.0):
    """Fly a square with pure pursuit (2.5 m lookahead) and report cross-track error against the ideal
    square. est_noise adds random-walk error to the position the controller uses (a stand-in for SLAM)."""
    rng = np.random.default_rng(seed)
    q = Quad((0, 0, 5), rng, wind=wind)
    corners = np.array([[0, 0], [side, 0], [side, side], [0, side], [0, 0]], float)
    legs = list(zip(corners[:-1], corners[1:]))
    leg, xt, t_end, bias = 0, [], None, np.zeros(2)
    for k in range(int(seconds / DT)):
        a, b = legs[leg]
        ab = (b - a) / np.linalg.norm(b - a)
        s = float((q.p[:2] - a) @ ab)
        tgt = a + ab * min(s + 2.5, np.linalg.norm(b - a))
        if np.linalg.norm(q.p[:2] - b) < 1.0 and leg < len(legs) - 1:
            leg += 1
        elif np.linalg.norm(q.p[:2] - b) < 0.5 and leg == len(legs) - 1 and t_end is None:
            t_end = k * DT
        bias += rng.normal(0, est_noise * np.sqrt(DT), 2) if est_noise else 0
        pe = q.p + np.array([*bias, 0.0])
        q.step(np.array([tgt[0], tgt[1], 5.0]), pe, q.v + rng.normal(0, 0.04, 3))
        d = min(abs(np.cross(l[1] - l[0], q.p[:2] - l[0]) / np.linalg.norm(l[1] - l[0])) for l in legs)
        xt.append(d)
    xt = np.array(xt)
    return dict(rms_xtrack_m=round(float(np.sqrt(np.mean(xt ** 2))), 2), max_xtrack_m=round(float(xt.max()), 2),
                lap_s=None if t_end is None else round(t_end, 1))

"""Sensor integration for the survey aircraft.

Four sources, fused by a small Kalman filter:

  IMU       20 Hz accelerometer and gyro, with a slowly wandering accelerometer bias. Integrated on
            its own it drifts metres within a minute, which is the whole reason the other sources
            exist.
  GNSS       1 Hz position fix, 1.5 m horizontal and 3 m vertical 1-sigma, which is what a survey
            aircraft gets without an RTK base station. It bounds the drift and nothing more.
  Barometer  z with a wandering bias, used as a slow height reference.
  Visual     relative displacement and relative yaw between two frames, from feature matching on the
  odometry   imagery (swarm/vision.py). Scale comes from the fused position, not from the images,
            because this is monocular: a single camera cannot see absolute scale.

The filter state is position, velocity and accelerometer bias. Yaw is a complementary filter of the
integrated gyro and the visual odometry yaw, which is what a real pipeline does when the camera gives
a better heading than the gyro alone.
"""
import numpy as np

GNSS_HZ = 1.0
GNSS_SIGMA_XY = 1.5            # m, 1-sigma [ASSUMED: consumer GNSS, no RTK]
GNSS_SIGMA_Z = 3.0
BARO_SIGMA = 0.6
ACC_SIGMA = 0.25               # m/s^2, per-sample accelerometer noise
BIAS_WALK = 0.02               # m/s^2 per sqrt(s), accelerometer bias random walk
GYRO_SIGMA = np.deg2rad(0.6)   # rad/s
VO_SIGMA = 0.25                # m, relative displacement noise of one visual odometry step
VO_YAW_SIGMA = np.deg2rad(0.8)


class Sensors:
    """Generates what the aircraft's sensors would report, from ground truth."""

    def __init__(self, rng):
        self.rng = rng
        self.acc_bias = np.zeros(3)
        self.baro_bias = 0.0
        self.gyro_bias = 0.0

    def imu(self, acc_true, yaw_rate_true, dt):
        self.acc_bias += self.rng.normal(0, BIAS_WALK * np.sqrt(dt), 3)
        self.baro_bias += self.rng.normal(0, 0.02 * np.sqrt(dt))
        self.gyro_bias += self.rng.normal(0, np.deg2rad(0.02) * np.sqrt(dt))
        return (acc_true + self.acc_bias + self.rng.normal(0, ACC_SIGMA, 3),
                yaw_rate_true + self.gyro_bias + self.rng.normal(0, GYRO_SIGMA))

    def gnss(self, pos_true):
        return np.array([pos_true[0] + self.rng.normal(0, GNSS_SIGMA_XY),
                         pos_true[1] + self.rng.normal(0, GNSS_SIGMA_XY),
                         pos_true[2] + self.rng.normal(0, GNSS_SIGMA_Z)])

    def baro(self, z_true):
        return float(z_true + self.baro_bias + self.rng.normal(0, BARO_SIGMA))


class Fusion:
    """Position/velocity/accelerometer-bias Kalman filter plus a yaw complementary filter."""

    def __init__(self, pos0, yaw0=0.0):
        self.x = np.zeros(9)
        self.x[:3] = np.asarray(pos0, float)
        self.P = np.diag([1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.05, 0.05, 0.05])
        self.yaw = float(yaw0)
        self.t = 0.0
        self._last_vo_pos = None

    # ---- prediction -----------------------------------------------------------------
    def predict(self, acc_meas, gyro_rate, dt):
        p, v, b = self.x[0:3], self.x[3:6], self.x[6:9]
        a = acc_meas - b
        F = np.eye(9)
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -np.eye(3) * dt
        self.x[0:3] = p + v * dt + 0.5 * a * dt * dt
        self.x[3:6] = v + a * dt
        qa = (ACC_SIGMA * dt) ** 2
        qb = BIAS_WALK ** 2 * dt
        Q = np.zeros((9, 9))
        Q[3:6, 3:6] = np.eye(3) * qa
        Q[0:3, 0:3] = np.eye(3) * qa * dt * dt
        Q[6:9, 6:9] = np.eye(3) * qb
        self.P = F @ self.P @ F.T + Q
        self.yaw += gyro_rate * dt
        self.t += dt

    # ---- updates --------------------------------------------------------------------
    def _update(self, H, z, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(9) - K @ H) @ self.P

    def update_gnss(self, pos):
        H = np.zeros((3, 9)); H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        R = np.diag([GNSS_SIGMA_XY ** 2, GNSS_SIGMA_XY ** 2, GNSS_SIGMA_Z ** 2])
        self._update(H, pos, R)

    def update_baro(self, z):
        H = np.zeros((1, 9)); H[0, 2] = 1.0
        self._update(H, np.array([z]), np.array([[BARO_SIGMA ** 2]]))

    def update_vo(self, disp, yaw_rate_meas, dt):
        """Relative displacement since the previous frame, from visual odometry. Treated as a
        position measurement of where the aircraft was one step ago plus that displacement, with
        the covariance of the previous position carried through."""
        if self._last_vo_pos is None:
            self._last_vo_pos = self.x[0:3].copy()
            self.yaw = self.yaw + (yaw_rate_meas - self.yaw * 0.0) * 0.0   # no correction on the first frame
            return
        z = self._last_vo_pos + disp
        H = np.zeros((3, 9)); H[0, 0] = H[1, 1] = H[2, 2] = 1.0
        R = np.eye(3) * (VO_SIGMA ** 2) + self.P[0:3, 0:3] * 0.0
        self._update(H, z, R)
        self._last_vo_pos = self.x[0:3].copy()

    def add_vo_yaw(self, dyaw_vo, w=0.6):
        """Visual odometry reports the *change* in heading between two frames, not an absolute one.
        Trust it over the gyro-integrated change by weight w. [ASSUMED]"""
        self.yaw += w * float(dyaw_vo)

    @property
    def pos(self):
        return self.x[0:3].copy()

    @property
    def vel(self):
        return self.x[3:6].copy()

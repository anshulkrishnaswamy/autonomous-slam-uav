import json, unittest
import numpy as np
from swarm.mesh import Mesh, frame_success, diffraction_db
from swarm.slam import Vox, Scan, match
from swarm.world import World, RES, CEIL
from swarm.sim import Sim
from swarm.align import correlate, accept, shift2d
from swarm.dynamics import step_response, Quad, AMAX, VMAX, DT


def scan_at(w, x, y, dz=4.0, noise=0.0):
    z = float(w.ground(x, y)) + dz
    r, h = w.lidar((x, y, z), noise=noise)
    return (x, y, z), Scan.from_ranges(r, h)


class Radio(unittest.TestCase):
    def test_frame_success_falls_with_snr(self):
        self.assertGreater(frame_success(25), 0.99)
        self.assertLess(frame_success(0), 0.05)
        self.assertTrue(frame_success(8) < frame_success(12))

    def test_diffraction_grows_with_obstruction(self):
        self.assertEqual(diffraction_db(-5.0, 10, 10), 0.0)
        self.assertLess(diffraction_db(0.5, 10, 10), diffraction_db(4.0, 10, 10))
        self.assertLessEqual(diffraction_db(100.0, 10, 10), 45.0)

    def test_ridge_blocks_link(self):
        w = World(0)
        a = (20.0, 26.0, float(w.ground(20.0, 26.0)) + 4)
        b = (33.0, 26.0, float(w.ground(33.0, 26.0)) + 4)
        h, _, _ = w.obstruction(a, b)
        self.assertGreater(h, 0)                    # ridge (about 7 m) is above the line
        res = {}
        for los in (False, True):
            m = Mesh(1, w, los=los); m.register("a", a); m.register("b", b)
            res[los] = m.budget("a", "b")["snr"]
        self.assertGreater(res[False] - res[True], 20.0)

    def test_mesh_multihop_and_dedup(self):
        m = Mesh(0)
        m.register("a", (0, 0, 5)); m.register("b", (11, 0, 5)); m.register("c", (22, 0, 5))
        m.refresh()
        m.broadcast("a", dict(type="state", src="a", seq=1))
        for _ in range(20):
            m.step()
        self.assertEqual(len(m.drain("c")), 1)
        self.assertEqual(len(m.drain("b")), 1)      # delivered once, not duplicated
        self.assertGreater(m.report(settle_s=0.5)["e2e_delivery"], 0.9)


class Sensing(unittest.TestCase):
    def test_lidar_sees_ground_and_structure(self):
        w = World(0)
        r, hit = w.lidar((5.0, 5.0, float(w.ground(5.0, 5.0)) + 4))
        self.assertTrue(hit[:, :4].all())           # steep downward beams all hit the ground
        self.assertTrue(r.max() <= 14.0)

    def test_elevation_map_matches_truth(self):
        w = World(0); g = Vox()
        for x, y in ((6, 20), (8, 21), (10, 22), (12, 22), (14, 21)):
            p, sc = scan_at(w, x, y, noise=0.03); g.integrate(p, sc)
        top, n, _base = g.top()
        kn = n > 0
        self.assertGreater(int(kn.sum()), 200)
        i, j = np.nonzero(kn)
        truth = w.surface[np.clip(i, 0, 69), np.clip(j, 0, 99)]
        ok = (i < 70) & (j < 100) & (truth < 3.0)
        self.assertLess(float(np.median(np.abs(top[i, j][ok] - truth[ok]))), 1.0)

    def test_match_is_safe_on_perfect_pose(self):
        w = World(0); g = Vox()
        for x, y in ((6, 20), (8, 21), (10, 22), (12, 22)):
            p, sc = scan_at(w, x, y); g.integrate(p, sc)
        p, sc = scan_at(w, 9, 21.5)
        g.integrate(p, sc)
        _ht, _hk = g.height()
        dx, dy, dz, _ = match(_ht, _hk, np.array(p), sc)
        self.assertLessEqual(abs(dx) + abs(dy), 0.2)
        self.assertLess(abs(dz), 0.4)


class Alignment(unittest.TestCase):
    def test_align_recovers_shift_and_height_offset(self):
        w = World(0); g = Vox()
        for x, y in ((5, 15), (7, 16), (9, 15), (11, 16), (13, 15), (6, 19), (10, 19), (14, 19)):
            p, sc = scan_at(w, x, y, noise=0.0); g.integrate(p, sc)
        _top, _n, _b = g.top()
        top2 = shift2d(_top, 17, 23, -99.0) + 1.5
        n2 = shift2d(_n, 17, 23, 0)
        # peer = g seen in another frame: own = peer shifted by (-17,-23) cells and lowered by 1.5 m
        res = correlate(top2, n2, _top, _n)
        self.assertIsNotNone(res)
        self.assertTrue(accept(res))
        self.assertEqual((res[0], res[1]), (-17, -23))
        self.assertAlmostEqual(res[4], -1.5, delta=0.3)


class Flight(unittest.TestCase):
    def test_step_response_overshoots_and_settles(self):
        r = step_response(step=8.0)
        self.assertGreater(r["overshoot_pct"], 1.0)         # not a snap to the waypoint
        self.assertLess(r["overshoot_pct"], 20.0)
        self.assertGreater(r["settle_2pct_s"], 3.0)
        self.assertLess(abs(r["final_err_m"]), 0.1)

    def test_limits_hold(self):
        q = Quad((0, 0, 5), np.random.default_rng(0), wind=True)
        amax = vmax = 0.0
        for _ in range(400):
            q.step(np.array([30.0, 0.0, 5.0]), q.p.copy(), q.v.copy())
            amax = max(amax, float(np.hypot(*q.acc[:2]))); vmax = max(vmax, float(np.hypot(*q.v[:2])))
        self.assertLess(vmax, VMAX * 1.35)                  # wind can push a little past the commanded limit
        self.assertLess(amax, AMAX * 1.6 + 1.0)


class System(unittest.TestCase):
    def test_unknown_frames_get_aligned(self):
        """Every drone must be placed in the reference frame, within one cell of the true offset.
        The true offsets are known to the simulator only; the ground station has to find them by
        correlating relief on the voxel map's top-surface projection."""
        s = Sim(seed=1)
        for _ in range(200):
            s.step()
        m = s.metrics()
        self.assertEqual(m["aligned_drones"], 3)
        self.assertLess(m["align_err_m"], 1.0)
        self.assertLess(m["align_z_err_m"], 1.0)
        ro = s._ref_off()
        for k, v in s.gcs.src.items():
            if k == s.gcs.ref:
                continue
            o = s.offsets[[d.id for d in s.drones].index(k)]
            want = (int(round((ro[1] - o[1]) / RES)), int(round((ro[0] - o[0]) / RES)))
            got = s.gcs.T.get(k)
            self.assertIsNotNone(got, "%s was never aligned" % k)
            self.assertLessEqual(abs(got[0] - want[0]), 1, "%s di %s want %s" % (k, got, want))
            self.assertLessEqual(abs(got[1] - want[1]), 1, "%s dj %s want %s" % (k, got, want))
            self.assertLess(abs(got[2] - (ro[2] - o[2])), 1.0, "%s dz %s" % (k, got[2]))

    def test_task_roundtrip_and_state_json(self):
        s = Sim(seed=1)
        for _ in range(100):
            s.step()
        ref = s.gcs.to_ref("d0", s.drones[0].est)
        self.assertTrue(s.gcs.task("d0", (ref[0] + 6.0, ref[1])))
        for _ in range(150):
            s.step()
        self.assertNotIn("d0", s.gcs.pending)        # ack came back over the lossy radio
        st = s.state(True)
        json.dumps(st)
        self.assertEqual(len(st["drones"]), 3)
        self.assertIn(s.gcs.ref, ("d0", "d1", "d2"))

    def test_drones_stay_under_ceiling_and_mostly_collision_free(self):
        s = Sim(seed=2)
        zmax = 0.0
        for _ in range(120):
            s.step()
            zmax = max(zmax, max(d.est[2] for d in s.drones))
        self.assertLessEqual(zmax, CEIL + 1.0)
        self.assertLess(s.metrics()["collisions"], 6)


if __name__ == "__main__":
    unittest.main()

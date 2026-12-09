import json, unittest
import numpy as np
from swarm.mesh import Mesh, p_deliver
from swarm.slam import Grid, match
from swarm.world import World, RES
from swarm.sim import Sim
from swarm.align import correlate, accept, shift2d


class T(unittest.TestCase):
    def test_link_model(self):
        self.assertEqual(p_deliver(5), 1.0)
        self.assertEqual(p_deliver(30), 0.0)
        self.assertTrue(0 < p_deliver(18) < 1)

    def test_mesh_multihop(self):
        m = Mesh(0)
        m.register("a", (0, 0)); m.register("b", (11, 0)); m.register("c", (22, 0))
        m.broadcast("a", dict(type="state", src="a", seq=1))
        for _ in range(4):
            m.step()
        self.assertEqual(len(m.drain("c")), 1)   # reached c only via b
        self.assertEqual(len(m.drain("b")), 1)   # delivered once, not duplicated

    def test_lidar_hits_wall(self):
        w = World(0)
        ang, r, hit = w.lidar(5.0, 5.0)
        self.assertTrue(hit.any() and r.max() <= 9.0)

    def test_mapping_marks_wall(self):
        w = World(0); g = Grid()
        for _ in range(3):
            ang, r, hit = w.lidar(5.0, 5.0)
            g.integrate(5.0, 5.0, ang, r, hit)
        self.assertGreater(g.occupied_mask().sum(), 10)

    def test_match_recovers_shift(self):
        w = World(0); g = Grid()
        for px, py in ((6.0, 20.0), (7.0, 21.0), (5.0, 19.0), (8.0, 20.0)):
            a, r, h = w.lidar(px, py, noise=0.0); g.integrate(px, py, a, r, h)
        a, r, h = w.lidar(6.0, 20.0, noise=0.0)
        dx, dy, _ = match(g, 6.2, 19.9, a, r, h)
        self.assertLess(abs(6.2 + dx - 6.0) + abs(19.9 + dy - 20.0), 0.3)

    def test_align_recovers_known_shift(self):
        w = World(0); g = Grid()
        for px, py in ((6.0, 20.0), (7.0, 21.0), (5.0, 19.0), (8.0, 20.0), (9.0, 22.0), (12.0, 22.0)):
            a, r, h = w.lidar(px, py, noise=0.0); g.integrate(px, py, a, r, h)
        moved = shift2d(g.l, 17, 23)
        res = correlate(g.l, moved)
        self.assertTrue(accept(res))
        self.assertEqual((res[0], res[1]), (17, 23))

    def test_unknown_frames_get_aligned(self):
        s = Sim(seed=0)
        for _ in range(120):
            s.step()
        m = s.metrics()
        self.assertEqual(m["aligned_drones"], 3)
        self.assertLess(m["align_err_m"], 1.0)

    def test_task_roundtrip_and_state_json(self):
        s = Sim(seed=0)
        for _ in range(100):
            s.step()
        ref = s.gcs.to_ref("d0", s.drones[0].est)
        self.assertTrue(s.gcs.task("d0", (ref[0] + 6.0, ref[1])))
        for _ in range(80):
            s.step()
        self.assertNotIn("d0", s.gcs.pending)        # ack came back over the mesh
        st = s.state(True)
        json.dumps(st)
        self.assertEqual(len(st["drones"]), 3)
        self.assertEqual(s.gcs.ref, "d0")

    def test_slam_beats_dead_reckoning_on_average(self):
        errs = {}
        for slam in (False, True):
            e = []
            for sd in (2, 3):
                s = Sim(seed=sd, slam=slam)
                for _ in range(300):
                    s.step()
                e.append(s.metrics()["pose_err_mean_m"])
            errs[slam] = np.mean(e)
        self.assertLess(errs[True], errs[False])


if __name__ == "__main__":
    unittest.main()

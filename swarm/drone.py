"""One UAV: flight dynamics with a cascade controller, noisy odometry and barometer, 3-D lidar,
2.5-D scan-matching SLAM with loop closure, peer-map alignment from an unknown start frame,
frontier exploration with terrain-following altitude, telemetry.
Yaw is rate-limited and flown, but the lidar is 360 degrees and compass-referenced, so it does not change sensing."""
from collections import deque
import numpy as np
from .world import RES, GW as W, GH as H, CEIL, CLEAR, FLY_MAX
from .slam import Vox, Scan, match, relief_of, pack, unpack
from .align import correlate, accept, shift2d
from .dynamics import Quad, DT, VMAX, VZMAX

SUB = int(round(0.5 / DT))      # physics steps per swarm tick (tick = 0.5 s)
TAKEOFF_TICKS = 8
DELTA_CAP = int(__import__('os').environ.get('DELTA_CAP', 4000))   # voxels per map broadcast


def dist_to_polyline(p, pts):
    best = 1e9
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 < 1e-9 else float(np.clip(((p - a) @ ab) / L2, 0, 1))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


class Drone:
    def __init__(self, did, start, world, mesh, seed, slam=True, loop=True, offset=(0.0, 0.0, 0.0),
                 kinematic=False, wind=True):
        self.id = did
        self.world = world
        self.mesh = mesh
        self.slam_on, self.loop_on, self.kinematic = slam, loop, kinematic
        self.rng = np.random.default_rng(seed)
        self.off = np.array(offset, float)            # world -> own frame (unknown to the drone)
        g0 = float(world.ground(*start))
        self.quad = Quad((start[0], start[1], g0 + 0.15), np.random.default_rng(seed + 7), wind=wind and not kinematic)
        self.est = self.quad.p + self.off             # own frame (x, y, z)
        self.z_launch = float(self.est[2])
        self.zbias = 0.0
        self.zc = 0.0
        self.grid = Vox()
        self.view_known = np.zeros((H, W), bool)
        self.view_top = np.full((H, W), -99.0, np.float32)
        self.view_marg = np.zeros((H, W), np.float32)
        self.hazards = {}
        self.trail = []
        self.seq = 0
        self.goal = None
        self.task_id = 0
        self.peers = {}
        self.peer_top, self.peer_n, self.peer_T, self.peer_vox = {}, {}, {}, {}
        self.path = []
        self.plan_pos = self.est[:2].copy()
        self.target = None
        self.sp = self.est.copy()
        self.slip = self.rng.normal(0, 0.03)
        self.battery = 100.0
        self.collisions = 0
        self._last_hit = -99
        self.now = 0
        self.commit, self.commit_until, self.blacklist = None, 0, {}
        self.progress_ref = (0, self.est[:2].copy())
        self.nodes, self.seq_edges, self.loop_edges = [], [], []
        self.last_lc = -999
        self.closures = 0
        self.sent_vox, self.sent_msgs = 0, 0
        self.log = dict(xt_est=[], xt_true=[], slam_xy=[], slam_z=[], spd=[])
        self.req_alt = self.est[2]
        mesh.register(did, self.quad.p)

    # ---- merged view: own map plus aligned peer maps ------------------------------------
    def build_view(self):
        top, kn = self.grid.height()
        vt, cnt, _ = self.grid.top()
        kn = (kn > 0) | (cnt > 0)
        top = np.where(cnt > 0, np.maximum(vt, top), top)
        top = top.copy(); kn = kn.copy()
        for src, T in self.peer_T.items():
            if T is None:
                continue
            pt = shift2d(self.peer_top[src], T[0], T[1], -99.0) + T[2]
            pk = shift2d(self.peer_n[src], T[0], T[1], 0) > 0
            take = pk & ~kn
            top[take] = pt[take]
            kn |= take
        rel = relief_of(np.where(kn, top, 0.0), kn)
        # a wall seen only from below is probably taller than its highest return: extra altitude margin
        self.view_marg = np.where(rel > 2.0, 0.25 * np.minimum(rel, 8.0), 0.0).astype(np.float32)
        self.view_known, self.view_top = kn, top

    def _align_peers(self, tick):
        for src in list(self.peer_top):
            res = correlate(self.peer_top[src], self.peer_n[src], self.grid.base, self.grid.top()[1])
            if accept(res):
                self.peer_T[src] = (res[0], res[1], res[4])

    # ---- planning ---------------------------------------------------------------------------
    def _blocked(self):
        tall = self.view_known & (self.view_top > FLY_MAX)
        for c, until in list(self.hazards.items()):
            if until > self.now:
                tall[c] = True
            else:
                del self.hazards[c]
        core = tall.copy()
        for _ in range(2):                  # two cells (1 m) of margin for control error and pose error
            p = np.pad(tall, 1)
            tall = tall | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        # near the drone only real obstacles block, so it can always back out of a margin
        i, j = self._cell(self.est)
        a0, b0 = max(0, i - 3), max(0, j - 3)
        tall[a0:i + 4, b0:j + 4] = core[a0:i + 4, b0:j + 4]
        if core[i, j]:                       # the map says we are inside something: allow a way out
            tall[a0:i + 4, b0:j + 4] = False
        return tall

    def _bfs(self, start, is_goal, blocked, allow_unknown=False):
        prev = {start: None}
        dq = deque([start])
        seen = self.view_known
        while dq:
            c = dq.popleft()
            if c != start and is_goal(c):
                path = []
                while c is not None:
                    path.append(c)
                    c = prev[c]
                return path[::-1]
            i, j = c
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (i + di, j + dj)
                if n in prev or not (0 <= n[0] < H and 0 <= n[1] < W) or blocked[n]:
                    continue
                if not allow_unknown and not seen[n]:
                    continue
                prev[n] = c
                dq.append(n)
        return None

    def _cell(self, p):
        return (int(np.clip(p[1] / RES, 0, H - 1)), int(np.clip(p[0] / RES, 0, W - 1)))

    def _front_mask(self, blocked):
        pad = np.pad(~self.view_known, 1, constant_values=False)
        unk_nb = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        return self.view_known & unk_nb & ~blocked

    def _claimed(self):
        out = []
        for src, p in self.peers.items():
            T, t = self.peer_T.get(src), p.get("target")
            if t and T is not None:
                out.append((t[0] + T[1] * RES, t[1] + T[0] * RES))
        return out

    def plan(self, tick=0):
        self.build_view()
        self.now = tick
        blocked = self._blocked()
        s = self._cell(self.est)
        blocked[s] = False
        self.view_known[s] = True
        self.plan_pos = self.est[:2].copy()
        if self.goal:
            g = self._cell(self.goal)
            self.path = self._bfs(s, lambda c: c == g, blocked, allow_unknown=True) or []
            self.target, self.commit = tuple(self.goal), None
            return
        front = self._front_mask(blocked)
        if self.commit is not None and front[self.commit] and tick < self.commit_until:
            c = self.commit
            path = self._bfs(s, lambda x: x == c, blocked)
            if path:
                self.path = path
                return
        self.commit = None
        claimed = self._claimed()

        def ok_unclaimed(c):
            if not front[c] or self.blacklist.get(c, 0) > tick:
                return False
            x, y = (c[1] + .5) * RES, (c[0] + .5) * RES
            return all(np.hypot(x - t[0], y - t[1]) > 6.0 for t in claimed)

        def ok_any(c):
            return bool(front[c]) and self.blacklist.get(c, 0) <= tick
        path = self._bfs(s, ok_unclaimed, blocked) or self._bfs(s, ok_any, blocked)
        if path:
            e = path[-1]
            self.commit, self.commit_until = e, tick + 40
            self.target = ((e[1] + .5) * RES, (e[0] + .5) * RES)
        else:
            self.target = None
        self.path = path or []

    def _need_alt(self, cells):
        """Altitude needed over a list of cells: tallest known thing within one cell, plus clearance."""
        top = np.where(self.view_known, self.view_top + self.view_marg, -50.0)
        p = np.pad(top, 1, constant_values=-50.0)
        dil = np.maximum.reduce([p[1 + a:1 + a + H, 1 + b:1 + b + W] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        v = [dil[c] for c in cells if dil[c] > -49]
        return (max(v) + CLEAR) if v else None

    # ---- loop closure ---------------------------------------------------------------------
    def _try_loop_closure(self, tick):
        n = len(self.nodes) - 1
        if n < 60 or tick - self.last_lc < 40:
            return
        pn = self.nodes[n]["p"]
        cands = [m for m in range(0, n - 40) if np.hypot(*(self.nodes[m]["p"][:2] - pn[:2])) < 3.0]
        if not cands:
            return
        m = min(cands, key=lambda k: np.hypot(*(self.nodes[k]["p"][:2] - pn[:2])))
        g = Vox()
        for k in range(max(0, m - 2), min(n - 40, m + 3)):
            g.integrate(self.nodes[k]["p"], self.nodes[k]["scan"])
        cur = self.nodes[n]
        _ht, _hk = g.height()
        dx, dy, _, _ = match(_ht, _hk, pn, cur["scan"], search=1.5, step=0.25, pen=1.0, gain=12.0)
        self.last_lc = tick
        if dx == 0 and dy == 0:
            return
        self.loop_edges.append((m, n, pn[:2] + np.array([dx, dy]) - self.nodes[m]["p"][:2]))
        self._optimise()
        self.closures += 1

    def _optimise(self):
        N = len(self.nodes)
        P0 = self.nodes[0]["p"][:2]
        A = np.zeros((N - 1 + len(self.loop_edges) + 1, N))
        bx = np.zeros(A.shape[0]); by = np.zeros(A.shape[0])
        r = 0
        for i, d in enumerate(self.seq_edges):
            A[r, i + 1], A[r, i] = 1.0, -1.0
            bx[r], by[r] = d
            r += 1
        for m, n, d in self.loop_edges:
            w = 6.0
            A[r, n], A[r, m] = w, -w
            bx[r], by[r] = w * d[0], w * d[1]
            r += 1
        A[r, 0] = 100.0; bx[r], by[r] = 100.0 * P0[0], 100.0 * P0[1]
        X = np.linalg.lstsq(A, np.stack([bx, by], 1), rcond=None)[0]
        for nd, p in zip(self.nodes, X):
            nd["p"][:2] = p
        self.est[:2] = self.nodes[-1]["p"][:2]
        self.grid = Vox()
        for nd in self.nodes:
            self.grid.integrate(nd["p"], nd["scan"])
        self.trail = [nd["p"].copy() for nd in self.nodes]

    # ---- flight -----------------------------------------------------------------------------
    def _setpoint(self, tick):
        """Pure pursuit on the planned path, terrain-following altitude."""
        sp = self.est.copy()
        vmax = VMAX
        cells = self.path[:10]
        need = self._need_alt(cells) if cells else self._need_alt([self._cell(self.est)])
        if tick <= TAKEOFF_TICKS:
            need = max(need or 0.0, self.z_launch + 4.0)
        elif need is None:
            need = self.sp[2]
        need = min(need, CEIL)
        if len(self.path) > 1:
            k = min(4, len(self.path) - 1)
            sp[0], sp[1] = (self.path[k][1] + .5) * RES, (self.path[k][0] + .5) * RES
        sp[2] = need
        ahead = self._need_alt(self.path[:14]) if len(self.path) > 1 else need
        if ahead is not None and self.est[2] < ahead - 1.0:
            vmax = 0.25                                 # too low for what is ahead: climb first
        if tick <= TAKEOFF_TICKS:
            sp[:2] = self.est[:2]
        self.req_alt = need
        return sp, vmax

    def _fly(self, sp, vmax):
        p0 = self.quad.p.copy()
        est0 = self.est.copy()
        for _ in range(SUB):
            q = self.quad
            if self.kinematic:
                d = sp[:2] - (est0[:2] + (q.p[:2] - p0[:2]))
                n = np.hypot(*d)
                step = d / n * min(vmax * DT, n) if n > 1e-6 else np.zeros(2)
                dz = float(np.clip(sp[2] - (est0[2] + q.p[2] - p0[2]), -VZMAX * DT, VZMAX * DT))
                q.v = np.array([*(step / DT), dz / DT])
                q.p = q.p + np.array([*step, dz])
            else:
                pe = est0 + (q.p - p0)
                vm = q.v + np.array([*self.rng.normal(0, 0.04, 2), self.rng.normal(0, 0.04)])
                yaw = np.arctan2(q.v[1], q.v[0]) if np.hypot(*q.v[:2]) > 0.5 else None
                q.step(sp, pe, vm, vmax=vmax, yaw_cmd=yaw)
            # collisions against the true surface
            s = float(self.world.surf(*q.p[:2]))
            if s > q.p[2] - 0.2 and s > float(self.world.ground(*q.p[:2])) + 0.3:
                old = np.array(p0[:2]); q.p[:2] = old; q.v[:2] = 0.0
                self._hit = True
                s = float(self.world.surf(*q.p[:2]))
                if s > q.p[2] - 0.2 and s > float(self.world.ground(*q.p[:2])) + 0.3:   # already inside: step out
                    for r in (0.5, 1.0, 1.5, 2.0):
                        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                            c = q.p[:2] + r * np.array([np.cos(a), np.sin(a)])
                            if float(self.world.surf(*c)) < q.p[2] - 1.0:
                                q.p[:2] = c; s = float(self.world.surf(*c)); break
                        else:
                            continue
                        break
            if q.p[2] < s + 0.15:
                q.p[2] = s + 0.15; q.v[2] = max(q.v[2], 0.0)
        return self.quad.p - p0

    # ---- one tick ---------------------------------------------------------------------------
    def step(self, tick):
        for m in self.mesh.drain(self.id):
            self._on_msg(m)
        if tick % 3 == 0 or not self.path:
            self.plan(tick)
        sp, vmax = self._setpoint(tick)
        self.sp = sp
        self._hit = False
        disp = self._fly(sp, vmax)
        if self._hit:
            if tick - self._last_hit > 1:
                self.collisions += 1          # counted per episode, not per tick of rubbing
            self._last_hit = tick
        if self._hit:       # remember where we ran into something and replan around it
            dirn = sp[:2] - self.est[:2]
            nrm = np.hypot(*dirn)
            c = self._cell(self.est[:2] + (dirn / nrm * 0.8 if nrm > 1e-6 else 0.0))
            self.hazards[c] = tick + 150
            self.path = []
        # odometry: displacement with scale error, heading drift and noise; baro with a drifting bias
        c, s = np.cos(self.slip), np.sin(self.slip)
        d2 = np.array([c * disp[0] - s * disp[1], s * disp[0] + c * disp[1]])
        meas = d2 * (1 + self.rng.normal(0, 0.03)) + self.rng.normal(0, 0.03, 2)
        self.est[:2] = self.est[:2] + meas
        self.slip += self.rng.normal(0, 0.004)
        self.zbias += self.rng.normal(0, 0.05)
        self.est[2] = self.quad.p[2] + self.off[2] + self.zbias + self.rng.normal(0, 0.05) + self.zc
        self.battery = max(0.0, self.battery - 0.02 * float(np.hypot(*disp[:2])))
        if self.goal and np.hypot(*(np.array(self.goal) - self.est[:2])) < 1.0:
            self.goal = None
        t0, p0 = self.progress_ref
        if tick - t0 >= 12:
            if self.commit is not None and np.hypot(*(self.est[:2] - p0)) < 1.0 and not self.goal:
                self.blacklist[self.commit] = tick + 120
                self.commit = None
            self.progress_ref = (tick, self.est[:2].copy())
        r, hit = self.world.lidar(self.quad.p)
        scan = Scan.from_ranges(r, hit)
        if self.slam_on:
            _ht, _hk = self.grid.height()
            dx, dy, dz, _ = match(_ht, _hk, self.est, scan)
            self.est[:2] += np.array([dx, dy])
            self.est[2] += 0.4 * dz
            self.zc += 0.4 * dz
        self.grid.integrate(self.est, scan)
        self.mesh.move(self.id, self.quad.p)
        self.trail.append(self.est.copy())
        if self.nodes:
            self.seq_edges.append(self.est[:2] - self.nodes[-1]["p"][:2])
        self.nodes.append(dict(p=self.est.copy(), scan=scan))
        if self.slam_on and self.loop_on and tick % 10 == 0:
            self._try_loop_closure(tick)
        if tick % 15 == 0 and self.peer_top:
            self._align_peers(tick)
        # control / navigation error bookkeeping (own frame)
        if tick > TAKEOFF_TICKS + 4 and len(self.path) > 1:
            poly = np.array([self.plan_pos] + [[(c[1] + .5) * RES, (c[0] + .5) * RES] for c in self.path[:8]])
            self.log["xt_est"].append(dist_to_polyline(self.est[:2], poly))
            self.log["xt_true"].append(dist_to_polyline(self.quad.p[:2] + self.off[:2], poly))
        self.log["slam_xy"].append(float(np.hypot(*(self.est[:2] - (self.quad.p[:2] + self.off[:2])))))
        self.log["slam_z"].append(float(self.est[2] - (self.quad.p[2] + self.off[2])))
        self.log["spd"].append(float(np.hypot(*self.quad.v[:2])))
        self.seq += 1
        self.mesh.broadcast(self.id, dict(
            type="state", src=self.id, seq=self.seq, t=tick,
            pose=[round(float(self.est[0]), 2), round(float(self.est[1]), 2), round(float(self.est[2]), 2)],
            target=None if self.target is None else [round(float(self.target[0]), 1), round(float(self.target[1]), 1)],
            batt=round(float(self.battery), 1), task=self.task_id))
        if tick % 4 == 0:
            idx, vals = self.grid.take_delta(cap=DELTA_CAP, rng=self.rng)
            if len(idx):
                self.seq += 1
                body = pack(idx, vals)
                self.sent_vox += len(idx); self.sent_msgs += 1
                self.mesh.broadcast(self.id, dict(type="cells", src=self.id, seq=self.seq, t=tick,
                                                  vox=body, n=int(len(idx))))

    def _on_msg(self, m):
        src = m["src"]
        if src == self.id:
            return
        if m["type"] == "state":
            self.peers[src] = dict(pose=m["pose"], target=m.get("target"))
        elif m["type"] == "cells":
            if src not in self.peer_top:
                self.peer_vox[src] = Vox()
                self.peer_top[src] = np.full((H, W), -99.0, np.float32)
                self.peer_n[src] = np.zeros((H, W), np.uint8)
                self.peer_T[src] = None
            idx, vals = unpack(m["vox"])
            self.peer_vox[src].apply_delta(idx, vals)
            self.peer_top[src], self.peer_n[src], _ = self.peer_vox[src].top()
        elif m["type"] == "task" and m["dst"] == self.id and m["task"] > self.task_id:
            self.task_id = m["task"]
            self.goal = tuple(m["goal"]) if m["goal"] else None
            self.path = []

    @property
    def true(self):
        return self.quad.p

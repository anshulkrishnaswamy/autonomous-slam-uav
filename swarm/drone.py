"""One UAV: noisy odometry, lidar, scan-matching SLAM with loop closure,
peer-map alignment from an unknown start frame, frontier exploration, telemetry.
Planar (2-D) kinematics, fixed altitude, fixed known yaw."""
from collections import deque
import numpy as np
from .world import RES, GW as W, GH as H
from .slam import Grid, match
from .align import correlate, accept, shift2d

SPEED = 1.2   # m per tick (tick = 0.5 s of sim time)


class Drone:
    def __init__(self, did, start, world, mesh, seed, slam=True, loop=True, offset=(0.0, 0.0)):
        self.id = did
        self.world = world
        self.mesh = mesh
        self.slam_on, self.loop_on = slam, loop
        self.rng = np.random.default_rng(seed)
        self.off = np.array(offset, float)          # world -> own frame (unknown to the drone)
        self.true = np.array(start, float)          # world frame
        self.est = self.true + self.off             # own frame; starts at (0,0) of its own map
        self.grid = Grid()
        self.view = self.grid
        self.trail = []
        self.seq = 0
        self.goal = None
        self.task_id = 0
        self.peers = {}
        self.peer_l, self.peer_seen, self.peer_T = {}, {}, {}
        self.path = []
        self.target = None
        self.slip = self.rng.normal(0, 0.03)
        self.battery = 100.0
        self.collisions = 0
        self.commit, self.commit_until, self.blacklist = None, 0, {}
        self.progress_ref = (0, self.est.copy())
        self.nodes, self.seq_edges, self.loop_edges = [], [], []
        self.last_lc = -999
        self.closures = 0
        mesh.register(did, start)

    # ---- merged view: own map plus aligned peer maps -------------------------
    def build_view(self):
        g = Grid()
        g.l, g.seen = self.grid.l.copy(), self.grid.seen.copy()
        for src, T in self.peer_T.items():
            if T is None:
                continue
            pl = shift2d(self.peer_l[src], T[0], T[1])
            ps = shift2d(self.peer_seen[src].astype(np.float32), T[0], T[1]) > 0.5
            take = ps & ~g.seen
            g.l[take] = pl[take]
            g.seen |= take
        self.view = g

    def _align_peers(self, tick):
        for src in list(self.peer_l):
            res = correlate(self.peer_l[src], self.grid.l)
            if accept(res):
                self.peer_T[src] = (res[0], res[1])

    # ---- planning ---------------------------------------------------------------
    def _blocked(self):
        occ = self.view.occupied_mask()
        p = np.pad(occ, 1)
        return occ | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]

    def _bfs(self, start, is_goal, blocked, allow_unknown=False):
        prev = {start: None}
        dq = deque([start])
        seen = self.view.seen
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
        pad = np.pad(~self.view.seen, 1, constant_values=False)
        unk_nb = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        return self.view.free_mask() & unk_nb & ~blocked

    def _claimed(self):
        out = []
        for src, p in self.peers.items():
            T, t = self.peer_T.get(src), p.get("target")
            if t and T is not None:
                out.append((t[0] + T[1] * RES, t[1] + T[0] * RES))
        return out

    def plan(self, tick=0):
        self.build_view()
        blocked = self._blocked()
        s = self._cell(self.est)
        blocked[s] = False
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

    # ---- loop closure -------------------------------------------------------------
    def _try_loop_closure(self, tick):
        n = len(self.nodes) - 1
        if n < 60 or tick - self.last_lc < 40:
            return
        pn = self.nodes[n]["p"]
        cands = [m for m in range(0, n - 40) if np.hypot(*(self.nodes[m]["p"] - pn)) < 3.0]
        if not cands:
            return
        m = min(cands, key=lambda k: np.hypot(*(self.nodes[k]["p"] - pn)))
        g = Grid()
        for k in range(max(0, m - 2), min(n - 40, m + 3)):
            nd = self.nodes[k]
            g.integrate(nd["p"][0], nd["p"][1], nd["ang"], nd["rng"], nd["hit"])
        cur = self.nodes[n]
        dx, dy, _ = match(g, pn[0], pn[1], cur["ang"], cur["rng"], cur["hit"], search=1.5, step=0.25, pen=1.0, gain=4.0)
        self.last_lc = tick
        if dx == 0 and dy == 0:
            return
        self.loop_edges.append((m, n, pn + np.array([dx, dy]) - self.nodes[m]["p"]))
        self._optimise()
        self.closures += 1

    def _optimise(self):
        N = len(self.nodes)
        rows = []
        P0 = self.nodes[0]["p"]
        A = np.zeros((N - 1 + len(self.loop_edges) + 1, N))
        bx = np.zeros(A.shape[0]); by = np.zeros(A.shape[0])
        r = 0
        for i, d in enumerate(self.seq_edges):            # edge i: node i -> i+1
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
        moved = np.abs(X - np.array([nd["p"] for nd in self.nodes])).max()
        for nd, p in zip(self.nodes, X):
            nd["p"] = p.copy()
        self.est = self.nodes[-1]["p"].copy()
        self.grid = Grid()
        for nd in self.nodes:
            self.grid.integrate(nd["p"][0], nd["p"][1], nd["ang"], nd["rng"], nd["hit"])
        self.trail = [nd["p"].copy() for nd in self.nodes]
        self.last_move = moved

    # ---- one tick ---------------------------------------------------------------------
    def step(self, tick):
        for m in self.mesh.drain(self.id):
            self._on_msg(m)
        if tick % 3 == 0 or not self.path:
            self.plan(tick)
        cmd = np.zeros(2)
        if len(self.path) > 1:
            k = min(2, len(self.path) - 1)
            wp = np.array([(self.path[k][1] + .5) * RES, (self.path[k][0] + .5) * RES])
            d = wp - self.est
            n = np.hypot(*d)
            if n > 1e-6:
                cmd = d / n * min(SPEED, n)
        if self.goal and np.hypot(*(np.array(self.goal) - self.est)) < 1.0:
            self.goal = None
        c, s = np.cos(self.slip), np.sin(self.slip)
        act = np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]])
        act = act * (1 + self.rng.normal(0, 0.03)) + self.rng.normal(0, 0.03, 2)
        nxt = self.true + act
        if self.world.occupied_xy(*nxt):
            self.collisions += 1
        else:
            self.true = nxt
        prev_est = self.est.copy()
        self.est = self.est + cmd
        self.slip += self.rng.normal(0, 0.004)
        self.battery = max(0.0, self.battery - 0.02 * np.hypot(*cmd))
        t0, p0 = self.progress_ref
        if tick - t0 >= 12:
            if self.commit is not None and np.hypot(*(self.est - p0)) < 1.0 and not self.goal:
                self.blacklist[self.commit] = tick + 120
                self.commit = None
            self.progress_ref = (tick, self.est.copy())
        ang, rng, hit = self.world.lidar(*self.true)
        if self.slam_on:
            dx, dy, _ = match(self.grid, *self.est, ang, rng, hit)
            self.est = self.est + np.array([dx, dy])
        self.grid.integrate(self.est[0], self.est[1], ang, rng, hit)
        self.mesh.move(self.id, self.true)
        self.trail.append(self.est.copy())
        if self.nodes:
            self.seq_edges.append(self.est - self.nodes[-1]["p"])
        self.nodes.append(dict(p=self.est.copy(), ang=ang, rng=rng, hit=hit))
        if self.slam_on and self.loop_on and tick % 10 == 0:
            self._try_loop_closure(tick)
        if tick % 15 == 0 and self.peer_l:
            self._align_peers(tick)
        self.seq += 1
        self.mesh.broadcast(self.id, dict(
            type="state", src=self.id, seq=self.seq, t=tick,
            pose=[round(float(self.est[0]), 2), round(float(self.est[1]), 2)],
            target=None if self.target is None else [round(float(self.target[0]), 1), round(float(self.target[1]), 1)],
            batt=round(float(self.battery), 1), task=self.task_id))
        if tick % 4 == 0:
            delta = self.grid.take_delta()
            if delta:
                self.seq += 1
                self.mesh.broadcast(self.id, dict(type="cells", src=self.id, seq=self.seq, t=tick, cells=delta))

    def _on_msg(self, m):
        src = m["src"]
        if src == self.id:
            return
        if m["type"] == "state":
            self.peers[src] = dict(pose=m["pose"], target=m.get("target"))
        elif m["type"] == "cells":
            if src not in self.peer_l:
                self.peer_l[src] = np.zeros((H, W), np.float32)
                self.peer_seen[src] = np.zeros((H, W), bool)
                self.peer_T[src] = None
            fl, fs = self.peer_l[src].ravel(), self.peer_seen[src].ravel()
            for k, v in m["cells"]:
                fl[k] = v / 10.0
                fs[k] = True
        elif m["type"] == "task" and m["dst"] == self.id and m["task"] > self.task_id:
            self.task_id = m["task"]
            self.goal = tuple(m["goal"]) if m["goal"] else None
            self.path = []

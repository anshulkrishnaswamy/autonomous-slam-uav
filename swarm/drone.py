"""One UAV: noisy odometry, lidar, scan-matching SLAM, frontier exploration,
and a telemetry client. Planar (2-D) kinematics, fixed altitude, fixed yaw."""
from collections import deque
import numpy as np
from .world import RES, W, H
from .slam import Grid, match

SPEED = 1.2   # m per tick (tick = 0.5 s of sim time)


class Drone:
    def __init__(self, did, start, world, mesh, seed, slam=True):
        self.id = did
        self.world = world
        self.mesh = mesh
        self.slam_on = slam
        self.rng = np.random.default_rng(seed)
        self.true = np.array(start, float)
        self.est = np.array(start, float)     # shared start frame is assumed
        self.grid = Grid()
        self.trail = []
        self.seq = 0
        self.goal = None          # operator task, (x, y)
        self.task_id = 0
        self.peers = {}
        self.path = []
        self.target = None
        self.slip = self.rng.normal(0, 0.03)   # persistent heading bias (rad)
        self.battery = 100.0
        self.collisions = 0
        self.commit = None
        self.commit_until = 0
        self.blacklist = {}
        self.progress_ref = (0, self.est.copy())
        mesh.register(did, start)

    # ---- planning on own map -------------------------------------------
    def _blocked(self):
        occ = self.grid.occupied_mask()
        p = np.pad(occ, 1)
        infl = occ | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
        return infl

    def _bfs(self, start, is_goal, blocked, allow_unknown=False):
        prev = {start: None}
        dq = deque([start])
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
                if n in prev or not (0 <= n[0] < H and 0 <= n[1] < W):
                    continue
                if blocked[n]:
                    continue
                if not allow_unknown and not self.grid.seen[n]:
                    continue
                prev[n] = c
                dq.append(n)
        return None

    def _cell(self, p):
        return (int(np.clip(p[1] / RES, 0, H - 1)), int(np.clip(p[0] / RES, 0, W - 1)))

    def _front_mask(self, blocked):
        seen = self.grid.seen
        pad = np.pad(~seen, 1, constant_values=False)
        unk_nb = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        return self.grid.free_mask() & unk_nb & ~blocked

    def plan(self, tick=0):
        blocked = self._blocked()
        s = self._cell(self.est)
        blocked[s] = False
        if self.goal:
            g = self._cell(self.goal)
            path = self._bfs(s, lambda c: c == g, blocked, allow_unknown=True)
            self.target = tuple(self.goal)
            self.commit = None
            self.path = path or []
            return
        front = self._front_mask(blocked)
        # keep the committed frontier while it is still a frontier (no dithering)
        if self.commit is not None and front[self.commit] and tick < self.commit_until:
            c = self.commit
            path = self._bfs(s, lambda x: x == c, blocked)
            if path:
                self.path = path
                return
        self.commit = None
        claimed = [p["target"] for p in self.peers.values() if p.get("target")]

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
            self.commit = e
            self.commit_until = tick + 40
            self.target = ((e[1] + .5) * RES, (e[0] + .5) * RES)
        else:
            self.target = None
        self.path = path or []

    # ---- one tick ---------------------------------------------------------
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
        # actual motion: commanded displacement, rotated by slip, scaled, plus noise
        c, s = np.cos(self.slip), np.sin(self.slip)
        act = np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]])
        act = act * (1 + self.rng.normal(0, 0.03)) + self.rng.normal(0, 0.03, 2)
        nxt = self.true + act
        if self.world.occupied_xy(*nxt):
            self.collisions += 1
        else:
            self.true = nxt
        self.est = self.est + cmd          # dead-reckoned odometry
        self.slip += self.rng.normal(0, 0.004)
        self.battery = max(0.0, self.battery - 0.02 * np.hypot(*cmd))
        # stuck detection: no progress toward a committed frontier -> blacklist it
        t0, p0 = self.progress_ref
        if tick - t0 >= 12:
            if self.commit is not None and np.hypot(*(self.est - p0)) < 1.0 and not self.goal:
                self.blacklist[self.commit] = tick + 120
                self.commit = None
            self.progress_ref = (tick, self.est.copy())
        # sense + SLAM
        ang, rng, hit = self.world.lidar(*self.true)
        if self.slam_on:
            dx, dy, _ = match(self.grid, *self.est, ang, rng, hit)
            self.est = self.est + np.array([dx, dy])
        self.grid.integrate(self.est[0], self.est[1], ang, rng, hit)
        self.mesh.move(self.id, self.true)   # radio sits at the true position
        self.trail.append(self.est.copy())
        # telemetry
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
        if m["type"] == "state" and m["src"] != self.id:
            self.peers[m["src"]] = dict(pose=m["pose"], target=m.get("target"))
        elif m["type"] == "cells" and m["src"] != self.id:
            self.grid.adopt(m["cells"])
        elif m["type"] == "task" and m["dst"] == self.id and m["task"] > self.task_id:
            self.task_id = m["task"]
            self.goal = tuple(m["goal"]) if m["goal"] else None
            self.path = []

"""Operator-side node. Aligns each drone's map (drawn in that drone's own frame)
to one reference frame, fuses them, and sends tasking back over the lossy mesh
with retry until acknowledged. The reference frame is the first drone to report."""
import numpy as np
from .world import GH as H, GW as W, RES
from .align import correlate, accept, shift2d


class GCS:
    id = "gcs"

    def __init__(self, mesh, xy):
        self.mesh = mesh
        mesh.register(self.id, xy)
        self.pos = xy
        self.tracks = {}
        self.src_l = {}
        self.T = {}          # source -> (di, dj) cells mapping source frame -> reference frame
        self.ref = None
        self.seq = 0
        self.pending = {}
        self.next_task = 1

    def to_ref(self, src, p):
        T = self.T.get(src)
        if T is None:
            return None
        return [round(p[0] + T[1] * RES, 2), round(p[1] + T[0] * RES, 2)]

    def task(self, drone, goal_ref):
        """goal_ref is in the operator picture (reference frame). Returns False when
        that drone's map is not yet aligned, because the goal cannot be expressed in its frame."""
        if goal_ref is None:
            self.pending[drone] = (self.next_task, None)
        else:
            T = self.T.get(drone)
            if T is None:
                return False
            self.pending[drone] = (self.next_task, [goal_ref[0] - T[1] * RES, goal_ref[1] - T[0] * RES])
        self.next_task += 1
        return True

    def _align(self):
        if self.ref is None:
            for s, a in self.src_l.items():
                if (a > 0.5).sum() >= 40:
                    self.ref = s
                    self.T[s] = (0, 0)
                    break
        if self.ref is None:
            return
        for s, a in self.src_l.items():
            if s == self.ref:
                continue
            res = correlate(a, self.src_l[self.ref])
            if accept(res):
                self.T[s] = (res[0], res[1])

    def step(self, tick):
        for m in self.mesh.drain(self.id):
            if m["type"] == "state":
                self.tracks[m["src"]] = dict(m, rx=tick)
                p = self.pending.get(m["src"])
                if p and m["task"] >= p[0]:
                    del self.pending[m["src"]]
            elif m["type"] == "cells":
                f = self.src_l.setdefault(m["src"], np.zeros((H, W), np.float32)).ravel()
                for k, v in m["cells"]:
                    f[k] = v / 10.0
        if tick % 15 == 0:
            self._align()
        for d, (tid, goal) in self.pending.items():
            self.seq += 1
            self.mesh.broadcast(self.id, dict(type="task", src=self.id, seq=self.seq,
                                              dst=d, task=tid, goal=goal), ttl=4)

    def fused(self):
        """Per cell, keep the observation with the largest |log-odds| (approximation, not Bayesian)."""
        out = np.zeros((H, W), np.float32)
        for s, g in self.src_l.items():
            T = self.T.get(s)
            if T is None:
                continue
            g = shift2d(g, T[0], T[1])
            take = np.abs(g) > np.abs(out)
            out[take] = g[take]
        return out

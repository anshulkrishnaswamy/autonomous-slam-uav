"""Operator-side node. Aligns each drone's map (drawn in that drone's own frame)
to one reference frame, fuses them, and sends tasking back over the lossy mesh
with retry until acknowledged. The reference frame is the first drone to report."""
import numpy as np
from .world import GH as H, GW as W, RES
from .align import correlate, accept, shift2d
from .slam import NONE


class GCS:
    id = "gcs"

    def __init__(self, mesh, xy):
        self.mesh = mesh
        mesh.register(self.id, xy)
        self.pos = xy
        self.tracks = {}
        self.src_top, self.src_n = {}, {}
        self.T = {}          # source -> (di, dj) cells mapping source frame -> reference frame
        self.ref = None
        self.seq = 0
        self.pending = {}
        self.next_task = 1

    def to_ref(self, src, p):
        T = self.T.get(src)
        if T is None:
            return None
        out = [round(p[0] + T[1] * RES, 2), round(p[1] + T[0] * RES, 2)]
        if len(p) > 2:
            out.append(round(p[2] + T[2], 2))
        return out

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
            for s, n in self.src_n.items():
                if (n > 0).sum() >= 300:
                    self.ref = s
                    self.T[s] = (0, 0, 0.0)
                    break
        if self.ref is None:
            return
        for s in self.src_top:
            if s == self.ref:
                continue
            res = correlate(self.src_top[s], self.src_n[s], self.src_top[self.ref], self.src_n[self.ref])
            if accept(res):
                self.T[s] = (res[0], res[1], res[4])

    def step(self, tick):
        for m in self.mesh.drain(self.id):
            if m["type"] == "state":
                self.tracks[m["src"]] = dict(m, rx=tick)
                p = self.pending.get(m["src"])
                if p and m["task"] >= p[0]:
                    del self.pending[m["src"]]
            elif m["type"] == "cells":
                ft = self.src_top.setdefault(m["src"], np.full((H, W), NONE, np.float32)).ravel()
                fn = self.src_n.setdefault(m["src"], np.zeros((H, W), np.uint8)).ravel()
                for k, v in m["cells"]:
                    ft[k] = v / 10.0
                    fn[k] = 1
        if tick % 15 == 0:
            self._align()
        for d, (tid, goal) in self.pending.items():
            self.seq += 1
            self.mesh.broadcast(self.id, dict(type="task", src=self.id, seq=self.seq,
                                              dst=d, task=tid, goal=goal), ttl=4)

    def fused(self):
        """Per cell, the tallest aligned observation (conservative for flight; not a Bayesian fusion).
        Returns (top, known) in the reference frame."""
        top = np.full((H, W), NONE, np.float32)
        known = np.zeros((H, W), bool)
        for s, g in self.src_top.items():
            T = self.T.get(s)
            if T is None:
                continue
            t = shift2d(g, T[0], T[1], NONE) + T[2]
            k = shift2d(self.src_n[s], T[0], T[1], 0) > 0
            take = k & (~known | (t > top))
            top[take] = t[take]
            known |= k
        return top, known

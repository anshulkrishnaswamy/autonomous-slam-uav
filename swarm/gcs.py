"""Operator-side node. Fuses what arrives over the mesh into one picture and
sends tasking back over the same lossy mesh with retry until acknowledged."""
import numpy as np
from .world import H, W


class GCS:
    id = "gcs"

    def __init__(self, mesh, xy):
        self.mesh = mesh
        mesh.register(self.id, xy)
        self.pos = xy
        self.tracks = {}
        self.src_l = {}
        self.seq = 0
        self.pending = {}     # drone -> (task_id, goal)
        self.next_task = 1

    def task(self, drone, goal):
        self.pending[drone] = (self.next_task, list(goal) if goal else None)
        self.next_task += 1

    def step(self, tick):
        for m in self.mesh.drain(self.id):
            if m["type"] == "state":
                self.tracks[m["src"]] = dict(m, rx=tick)
                p = self.pending.get(m["src"])
                if p and m["task"] >= p[0]:
                    del self.pending[m["src"]]
            elif m["type"] == "cells":
                g = self.src_l.setdefault(m["src"], np.zeros((H, W), np.float32))
                f = g.ravel()
                for k, v in m["cells"]:
                    f[k] = v / 10.0
        for d, (tid, goal) in self.pending.items():
            self.seq += 1
            self.mesh.broadcast(self.id, dict(type="task", src=self.id, seq=self.seq,
                                              dst=d, task=tid, goal=goal), ttl=4)

    def fused(self):
        """Per-cell: keep the observation with the largest |log-odds| (tagged
        approximation, not a Bayesian fusion)."""
        out = np.zeros((H, W), np.float32)
        for g in self.src_l.values():
            take = np.abs(g) > np.abs(out)
            out[take] = g[take]
        return out

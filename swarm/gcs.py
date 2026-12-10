"""Ground station-side node. Aligns each drone's map (drawn in that drone's own frame)
to one reference frame, fuses them, and sends tasking back over the lossy mesh
with retry until acknowledged. The reference frame is the first drone to report."""
import numpy as np
from .world import GH as H, GW as W, RES
from .align import correlate, accept, shift2d, shift3d
from .slam import Vox, NZ, NVX, NVY, S as S_, unpack


class GCS:
    id = "gcs"

    def __init__(self, mesh, xy):
        self.mesh = mesh
        mesh.register(self.id, xy)
        self.pos = xy
        self.tracks = {}
        self.src = {}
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
        """goal_ref is in the fused picture (reference frame). Returns False when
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
            for s, v in self.src.items():
                if (v.top()[1] > 0).sum() >= 300:
                    self.ref = s
                    self.T[s] = (0, 0, 0.0)
                    break
        if self.ref is None:
            return
        for s in self.src:
            if s == self.ref:
                continue
            _pt, _pn, _pb = self.src[s].top()
            _ot, _on, _ob = self.src[self.ref].top()
            res = correlate(_pt, _pn, _ot, _on)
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
                v = self.src.setdefault(m["src"], Vox())
                idx, vals = unpack(m["vox"])
                v.apply_delta(idx, vals)
        if tick % 15 == 0:
            self._align()
        for d, (tid, goal) in self.pending.items():
            self.seq += 1
            self.mesh.broadcast(self.id, dict(type="task", src=self.id, seq=self.seq,
                                              dst=d, task=tid, goal=goal), ttl=4)

    def fused_vox(self):
        """Fused voxel grid in the reference frame: per voxel the largest log-odds from any aligned drone."""
        out = np.zeros((NZ, NVY, NVX), np.uint8)
        for s, v in self.src.items():
            T = self.T.get(s)
            if T is None:
                continue
            np.maximum(out, shift3d(v.h, T[0] // S_, T[1] // S_, int(round(T[2] / RES / S_))), out=out)
        return out

    def fused(self):
        """Top-surface projection of the fused grid, for display and 2-D metrics."""
        f = Vox()
        f.h = self.fused_vox()
        return f.top()[:2]

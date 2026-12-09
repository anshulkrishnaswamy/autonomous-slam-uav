"""Lossy range-limited gossip mesh. Every node rebroadcasts unseen packets once
(TTL-limited). Delivery probability depends on distance; latency is one tick
per hop. Message bodies are JSON so the byte counts are real for the schema."""
import json
import numpy as np

R_FULL, R_MAX = 12.0, 25.0


def p_deliver(d):
    if d <= R_FULL:
        return 1.0
    if d >= R_MAX:
        return 0.0
    return 1.0 - (d - R_FULL) / (R_MAX - R_FULL)


class Mesh:
    def __init__(self, seed=1):
        self.pos = {}
        self.inbox = {}
        self.q = []
        self.seen = {}
        self.rng = np.random.default_rng(seed)
        self.tick = 0
        self.stats = dict(sent=0, delivered=0, dropped=0, bytes=0)

    def register(self, nid, xy):
        self.pos[nid] = tuple(xy)
        self.inbox.setdefault(nid, [])
        self.seen.setdefault(nid, set())

    def move(self, nid, xy):
        self.pos[nid] = tuple(xy)

    def links(self):
        ids = list(self.pos)
        out = []
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                d = float(np.hypot(*np.subtract(self.pos[ids[a]], self.pos[ids[b]])))
                if d < R_MAX:
                    out.append([ids[a], ids[b], round(p_deliver(d), 2)])
        return out

    def broadcast(self, src, msg, ttl=3):
        body = json.dumps(msg, separators=(",", ":"))
        key = (msg["src"], msg["seq"], msg["type"])
        self.seen[src].add(key)
        self._fan(src, body, key, ttl)

    def _fan(self, frm, body, key, ttl):
        for dst, xy in self.pos.items():
            if dst == frm:
                continue
            d = float(np.hypot(*np.subtract(self.pos[frm], xy)))
            self.stats["sent"] += 1
            self.stats["bytes"] += len(body)
            if self.rng.random() < p_deliver(d):
                self.q.append((self.tick + 1, dst, body, key, ttl))
            else:
                self.stats["dropped"] += 1

    def step(self):
        self.tick += 1
        due = [m for m in self.q if m[0] <= self.tick]
        self.q = [m for m in self.q if m[0] > self.tick]
        for _, dst, body, key, ttl in due:
            if key in self.seen[dst]:
                continue
            self.seen[dst].add(key)
            self.stats["delivered"] += 1
            self.inbox[dst].append(json.loads(body))
            if ttl > 1:
                self._fan(dst, body, key, ttl - 1)

    def drain(self, nid):
        m, self.inbox[nid] = self.inbox[nid], []
        return m

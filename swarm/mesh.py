"""Gossip mesh over a simulated radio channel.

Channel (all constants [ASSUMED], not measured):
  - log-distance path loss, 40 dB at 1 m, exponent 3.2 (clutter near the ground)
  - slow shadow fading per link (AR(1), 3 dB) plus a small per-frame fade (2 dB)
  - single knife-edge diffraction loss over the worst terrain/obstacle point on the straight line
    between the antennas (ITU-style approximation, capped at 45 dB), so a drone behind a ridge loses its link
  - 10 dBm transmit power, -90 dBm noise floor; frame success is a logistic function of SNR
  - messages are cut into 100 byte frames, each tried up to 3 times (link-layer ARQ)
  - latency = 5 ms processing + airtime at 2 Mb/s for every attempt + exponential jitter (mean 15 ms)
  - no channel contention or collisions: airtime is counted but does not delay anything
Gossip on top: every node rebroadcasts an unseen packet once (TTL limited). Message bodies are
JSON so the byte counts are real for the schema. Application-level retry and acknowledgement of
tasking lives in gcs.py."""
import json
import numpy as np

LAMBDA = 0.125            # 2.4 GHz
TX_DBM, NOISE_DBM = 10.0, -90.0
PL0, PL_EXP = 40.0, 3.2
SHADOW_SIGMA, SHADOW_RHO, FADE_SIGMA = 3.0, 0.9, 2.0
SNR50, SNR_W = 10.0, 1.6
FRAME, TRIES, RATE = 100, 3, 2e6
PROC_S, JITTER_S = 0.005, 0.015
DIFF_CAP = 45.0


def diffraction_db(h, d1, d2):
    """Single knife-edge loss. h: obstruction height above the line (negative = clear)."""
    v = h * np.sqrt(2.0 * (d1 + d2) / (LAMBDA * max(d1, 0.1) * max(d2, 0.1)))
    if v <= -0.78:
        return 0.0
    return float(min(DIFF_CAP, 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1)))


def frame_success(snr_db):
    p = 1.0 / (1.0 + np.exp(-(snr_db - SNR50) / SNR_W))
    return 1.0 - (1.0 - p) ** TRIES


class Mesh:
    def __init__(self, seed=1, world=None, los=True, dt=0.05):
        self.world = world
        self.los = los
        self.dt = dt
        self.pos = {}
        self.inbox = {}
        self.q = []
        self.seen = {}
        self.rng = np.random.default_rng(seed)
        self.now = 0.0
        self.tick = 0
        self.shadow = {}
        self.link = {}
        self.origin = {}          # key -> (t0, type)
        self.got = {}             # key -> set of receivers
        self.lat = []             # first-delivery end-to-end latencies (s)
        self.stats = dict(sent=0, delivered=0, dropped=0, bytes=0, bytes_ok=0, airtime_s=0.0)

    def register(self, nid, xyz):
        self.pos[nid] = tuple(map(float, xyz))
        self.inbox.setdefault(nid, [])
        self.seen.setdefault(nid, set())

    def move(self, nid, xyz):
        self.pos[nid] = tuple(map(float, xyz))

    # ---- link budget ------------------------------------------------------------------
    def _pair(self, a, b):
        return (a, b) if a < b else (b, a)

    def budget(self, a, b):
        """Per-link snapshot: distance, path loss, diffraction loss, SNR, frame success."""
        pa, pb = np.array(self.pos[a]), np.array(self.pos[b])
        d = max(1.0, float(np.linalg.norm(pa - pb)))
        pl = PL0 + 10 * PL_EXP * np.log10(d)
        diff = 0.0
        blocked = False
        if self.los and self.world is not None:
            h, d1, d2 = self.world.obstruction(pa, pb)
            diff = diffraction_db(h, d1, d2)
            blocked = h > 0
        key = self._pair(a, b)
        sh = self.shadow.get(key, 0.0)
        sh = SHADOW_RHO * sh + np.sqrt(1 - SHADOW_RHO ** 2) * SHADOW_SIGMA * self.rng.normal()
        self.shadow[key] = sh
        snr = TX_DBM - (pl + diff + sh) - NOISE_DBM
        return dict(d=d, pl=pl, diff=diff, blocked=blocked, snr=snr, p=float(frame_success(snr)))

    def refresh(self):
        """Recompute the link table once per tick from current positions."""
        self.link = {}
        ids = sorted(self.pos)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                self.link[(ids[i], ids[j])] = self.budget(ids[i], ids[j])

    def links(self):
        """[a, b, message-success quality, blocked] for pairs that still have some chance."""
        out = []
        for (a, b), l in self.link.items():
            q = l["p"] ** 3     # chance a three-frame message gets through
            if q > 0.02:
                out.append([a, b, round(float(q), 2), bool(l["blocked"])])
        return out

    # ---- sending ------------------------------------------------------------------------
    def broadcast(self, src, msg, ttl=3):
        body = json.dumps(msg, separators=(",", ":"))
        key = (msg["src"], msg["seq"], msg["type"])
        self.seen[src].add(key)
        self.origin[key] = (self.now, msg["type"])
        self.got[key] = set()
        self._fan(src, body, key, ttl)

    def _fan(self, frm, body, key, ttl):
        n = len(body)
        nfr = max(1, -(-n // FRAME))
        for dst in self.pos:
            if dst == frm:
                continue
            l = self.link.get(self._pair(frm, dst))
            if l is None:
                self.refresh(); l = self.link[self._pair(frm, dst)]
            self.stats["sent"] += 1
            self.stats["bytes"] += n
            ok, airtime = True, 0.0
            for f in range(nfr):
                fsz = min(FRAME, n - f * FRAME) + 20      # 20 byte header per frame
                fade = FADE_SIGMA * self.rng.normal()
                p = frame_success(l["snr"] + fade)
                got = False
                for t in range(TRIES):
                    airtime += fsz * 8 / RATE
                    if self.rng.random() < 1.0 / (1.0 + np.exp(-(l["snr"] + fade - SNR50) / SNR_W)):
                        got = True
                        break
                if not got:
                    ok = False
                    break
            self.stats["airtime_s"] += airtime
            if ok:
                due = self.now + PROC_S + airtime + self.rng.exponential(JITTER_S)
                self.q.append((due, dst, body, key, ttl))
                self.stats["bytes_ok"] += n
            else:
                self.stats["dropped"] += 1

    def step(self):
        """Advance the radio by dt seconds."""
        self.now += self.dt
        due = [m for m in self.q if m[0] <= self.now]
        self.q = [m for m in self.q if m[0] > self.now]
        for t, dst, body, key, ttl in sorted(due, key=lambda m: m[0]):
            if key in self.seen[dst]:
                continue
            self.seen[dst].add(key)
            self.stats["delivered"] += 1
            self.got[key].add(dst)
            self.lat.append(t - self.origin[key][0])
            self.inbox[dst].append(json.loads(body))
            if ttl > 1:
                self._fan(dst, body, key, ttl - 1)

    def drain(self, nid):
        m, self.inbox[nid] = self.inbox[nid], []
        return m

    # ---- reporting -------------------------------------------------------------------------
    def report(self, settle_s=5.0):
        """End-to-end delivery (every receiver that should get an original message), latency,
        and volume. Only messages older than settle_s are counted for delivery."""
        n = len(self.pos) - 1
        old = [k for k, (t0, _) in self.origin.items() if self.now - t0 >= settle_s]
        out = {}
        for typ in ("state", "cells", "task"):
            ks = [k for k in old if k[2] == typ]
            tot = len(ks) * n
            out[typ + "_delivery"] = round(sum(len(self.got[k]) for k in ks) / tot, 3) if tot else None
        tot = len(old) * n
        out["e2e_delivery"] = round(sum(len(self.got[k]) for k in old) / tot, 3) if tot else None
        lat = np.array(self.lat) * 1000 if self.lat else np.array([0.0])
        out.update(lat_mean_ms=round(float(lat.mean()), 1), lat_p95_ms=round(float(np.percentile(lat, 95)), 1))
        out["frame_loss"] = round(self.stats["dropped"] / max(1, self.stats["sent"]), 3)
        out["airtime_util"] = round(self.stats["airtime_s"] / max(self.now, 1e-6), 3)
        return out

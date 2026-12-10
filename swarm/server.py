"""Live simulation + operator API + static viewer, standard library only.
GET  /state[?truth=1]      fused picture, tracks, links, metrics
POST /task  {drone,x,y}    operator tasking, sent over the lossy mesh
POST /clear {drone}        cancel a task
POST /reset                restart the simulation
"""
import json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from .sim import Sim

ROOT = os.path.join(os.path.dirname(__file__), "..", "viewer")
lock = threading.Lock()
box = {"sim": Sim(), "rate": 4.0}


def loop():
    while True:
        with lock:
            box["sim"].step()
        time.sleep(1.0 / box["rate"])


class H(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/state":
            with lock:
                self._json(box["sim"].state("truth" in parse_qs(u.query)))
            return
        f = "index.html" if u.path in ("/", "") else u.path.lstrip("/")
        p = os.path.normpath(os.path.join(ROOT, f))
        if not p.startswith(os.path.normpath(ROOT)) or not os.path.isfile(p):
            self.send_error(404); return
        b = open(p, "rb").read()
        self.send_response(200)
        self.send_header("Content-Type", "text/html" if p.endswith(".html") else "text/javascript" if p.endswith(".js") else "text/plain")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            self._json({"error": "bad json"}, 400); return
        u = urlparse(self.path).path
        with lock:
            sim = box["sim"]
            ids = [d.id for d in sim.drones]
            if u == "/task" and body.get("drone") in ids:
                ok = sim.gcs.task(body["drone"], [float(body["x"]), float(body["y"])])
                self._json({"ok": ok} if ok else {"ok": False, "error": "drone map not aligned to the operator picture yet"}, 200 if ok else 409)
            elif u == "/clear" and body.get("drone") in ids:
                sim.gcs.task(body["drone"], None)
                self._json({"ok": True})
            elif u == "/reset":
                box["sim"] = Sim(seed=int(body.get("seed", 0)))
                self._json({"ok": True})
            else:
                self._json({"error": "unknown"}, 404)

    def log_message(self, *a):
        pass


def main(port=8765):
    for _ in range(int(os.environ.get('PRESTEP', 0))):   # optional warm start, used for screenshots
        box['sim'].step()
    threading.Thread(target=loop, daemon=True).start()
    print(f"viewer on http://127.0.0.1:{port}/")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    main()

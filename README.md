# autonomous-slam-uav

Distributed UAV swarm with three layers that meet in one picture:

1. **Swarm autonomy and multi-drone SLAM** (`swarm/drone.py`, `swarm/slam.py`)
2. **Telemetry mesh** carrying state, map deltas and tasking (`swarm/mesh.py`, `swarm/gcs.py`)
3. **Operator client** in the browser: 2-D fused map with click-to-task and a yaw-only HUD (`viewer/index.html`), and a 3-D / WebXR scene (`viewer/xr.html`)

The operator-layer concept follows the wearable command-and-control pattern: blue-force tracking, a spatial overlay, and tasking of unmanned assets from the operator's position.

Everything here is **simulated**. See `ASSUMPTIONS.md` before quoting any number.

## Run

    python3 -m unittest discover -s tests -t .     # 9 tests, ~20 s
    python3 run_headless.py 500 6 dr slam loop     # compare configs over 6 seeds
    python3 -m swarm.server                        # then open http://127.0.0.1:8765/

Needs Python 3 and numpy. The server uses only the standard library.

In the viewer: click the map to task the selected drone (keys 0/1/2 select), arrows turn the HUD, "toggle truth" overlays simulator ground truth.
Tasks travel over the lossy mesh and are re-sent until the drone's telemetry acknowledges them.

## What the headless runs show

3 drones, 500 ticks, 6 seeds, each drone mapping in its own unknown start frame (`docs/results_500_ticks.txt`):

| config | mean pose error | coverage (min to max) | surface IoU | map alignment error |
|---|---|---|---|---|
| dead reckoning | 2.01 m | 0.63 (0.54 to 0.73) | 0.175 | 3.56 m |
| scan-matching SLAM | 1.72 m | 0.62 (0.56 to 0.66) | 0.220 | 0.31 m |
| SLAM + loop closure | 1.50 m | 0.61 (0.56 to 0.64) | 0.224 | 0.31 m |
| SLAM, shared known frame (old setup) | 1.64 m | 0.67 (0.59 to 0.72) | 0.191 | 0.26 m |

- Exploration: the old frontier logic let drones dither between near-equal frontiers; coverage ranged 0.17 to 0.83 across seeds. Committing to one frontier and blacklisting stalled ones brought the spread to 0.56 to 0.66 (SLAM configs). Coverage is time-limited, not stuck: one seed reached 0.82 at 1000 ticks, then every drone reported no frontier left.
- Unknown start frames: drones align each other's maps by FFT cross-correlation. With dead reckoning the alignment is poor (3.56 m error) because the maps themselves drift; with scan matching it is 0.31 m, about one cell.
- Loop closure helps modestly (1.72 to 1.50 m, about 1.7 closures per run). It is translation-only and fires rarely.
- Worse than before: the earlier README claimed 0.70 m SLAM pose error. That number came from a shared start frame and from drones feeding peers' cells into their own matching map. With peers kept separate and frames unknown, the honest figure is 1.5 to 1.7 m. Surface IoU is still low (0.2 to 0.3).

![2-D operator view](docs/viewer.png)
![3-D view, desktop fallback](docs/xr_desktop_fallback.png)

## XR

`/xr.html` is a three.js scene (vendored in `viewer/vendor`, MIT) showing the fused map as extruded walls on a table model, tracks with trails, links, targets and the operator marker. Desktop: drag to orbit, wheel to zoom, click the table to task the selected drone, keys 0/1/2 select, `t` toggles ground truth. The "Enter VR" button appears only when the browser reports `immersive-vr` support. In a headset session: trigger tasks the selected drone to where the controller ray hits the table, squeeze cycles the selected drone. `/` is the 2-D fallback.

The WebXR session code path has **not been run on a headset or emulator**; only the desktop 3-D view was rendered and checked (software GL, screenshot above). Treat the headset path as untested.

## Layout

    swarm/world.py   ground-truth environment, lidar model
    swarm/slam.py    log-odds grid, correlative scan-to-map matching
    swarm/align.py   FFT cross-correlation to align maps from unknown frames
    swarm/drone.py   odometry noise, frontier exploration, loop closure, telemetry client
    swarm/mesh.py    range-limited lossy gossip mesh
    swarm/gcs.py     operator node: fusion and tasking with retry
    swarm/sim.py     wiring and metrics
    swarm/server.py  live sim + operator API + static viewer
    viewer/          2-D client, 3-D/WebXR client, vendored three.js

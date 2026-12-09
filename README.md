# autonomous-slam-uav

Distributed UAV swarm with three layers that meet in one picture:

1. **Swarm autonomy and multi-drone SLAM** (`swarm/drone.py`, `swarm/slam.py`)
2. **Telemetry mesh** carrying state, map deltas and tasking (`swarm/mesh.py`, `swarm/gcs.py`)
3. **Operator client** in the browser: fused map, tracks, link quality, click-to-task, and a wearable-style HUD (`viewer/index.html`)

The operator-layer concept follows the wearable command-and-control pattern: blue-force tracking, a spatial overlay, and tasking of unmanned assets from the operator's position.

Everything here is **simulated**. See `ASSUMPTIONS.md` before quoting any number.

## Run

    python3 -m unittest discover -s tests -t .     # 7 tests, ~15 s
    python3 run_headless.py 400                    # SLAM vs dead reckoning, 4 seeds
    python3 -m swarm.server                        # then open http://127.0.0.1:8765/

Needs Python 3 and numpy. The server uses only the standard library.

In the viewer: click the map to task the selected drone (keys 0/1/2 select), arrows turn the HUD, "toggle truth" overlays simulator ground truth.
Tasks travel over the lossy mesh and are re-sent until the drone's telemetry acknowledges them.

## What the headless run shows (400 ticks, 3 drones, 4 seeds, `docs/headless_results.txt`)

| | mean pose error | coverage | surface IoU |
|---|---|---|---|
| dead reckoning | 1.77 m | 0.56 | 0.22 |
| scan-matching SLAM | 0.70 m | 0.56 | 0.27 |

Scan matching cuts drift by roughly 2.5x in this model. It does not improve coverage, and per-seed coverage varies a lot (0.17 to 0.83): exploration sometimes stalls. That is an open defect, not a result.

![viewer](docs/viewer.png)

## Layout

    swarm/world.py   ground-truth environment, lidar model
    swarm/slam.py    log-odds grid, correlative scan-to-map matching
    swarm/drone.py   odometry noise, frontier exploration, telemetry client
    swarm/mesh.py    range-limited lossy gossip mesh
    swarm/gcs.py     operator node: fusion and tasking with retry
    swarm/sim.py     wiring and metrics
    swarm/server.py  live sim + operator API + static viewer
    viewer/          browser client

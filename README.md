# autonomous-slam-uav

Distributed UAV swarm with three layers that meet in one picture:

1. **Swarm autonomy and multi-drone SLAM** over a 3-D world: terrain, obstacles with height, flight dynamics and a cascade controller (`swarm/world.py`, `swarm/dynamics.py`, `swarm/drone.py`, `swarm/slam.py`, `swarm/align.py`)
2. **Telemetry mesh** over a simulated radio channel with path loss, terrain line of sight, packet loss, latency and jitter (`swarm/mesh.py`, `swarm/gcs.py`)
3. **Capture client** in the browser: the fused picture, a 2-D projection (`viewer/index.html`) and a 3-D / WebXR scene (`viewer/xr.html`), plus OBJ and PLY export of the fused map (`export.py`)

The product is a pipeline from physical reality to a 3-D vector file: a swarm flies a site, builds one shared map, and the ground station hands back a mesh file for an architectural survey, a damage assessment or a reconstruction. The swarm and its mesh are implementation detail; the fused picture and the exported file are the deliverable.

Everything here is **simulated**. See `ASSUMPTIONS.md` before quoting any number.

## Run

    python3 -m unittest discover -s tests -t .     # 13 tests, ~15 s
    python3 run_headless.py 500 4 dr slam loop     # compare configs over 4 seeds (about 45 s per config)
    python3 experiments.py                         # step response, waypoint tracking, link budget (2 s)
    python3 -m swarm.server                        # then open http://127.0.0.1:8765/

Needs Python 3 and numpy. The server uses only the standard library. In the viewer: click the map to task the selected drone (keys 0/1/2 select), "toggle truth" overlays simulator ground truth. Tasks travel over the lossy radio and are re-sent until the drone's telemetry acknowledges them.

## What changed: z axis, terrain, controller, radio

### 1. World and mapping in 3-D
- World: a 50 m x 35 m height field (0 to about 9 m of terrain: slope, undulation, a 7 m north-south ridge with a saddle, two hills) with obstacles that stand on it. Obstacles are 4.5 m, 6 m, 8 m and 9 m (a drone can climb over these), and 18 to 20 m walls and pillars (above the 16 m flight ceiling, so they block). Drones fly at altitude, follow the terrain with 2.5 m clearance, and climb to cross anything they can overfly.
- Lidar: 72 azimuths x 12 elevations from -70 to +18 degrees, 14 m range, so it sees terrain below and structure above. Adjacent downward beams that land on the same smooth surface are interpolated so ground is covered between lidar rings.
- **Map: a 3-D voxel occupancy grid**, 0.5 m default voxel edge, a hit count per voxel, occupied at 2 hits (`swarm/slam.py`). This replaced a 2.5-D elevation map: an elevation map cannot become a vector file, because it throws away everything that is not a top surface. What the voxel grid still cannot do: it is hit-count only, so it never marks space as free (no carving, no log-odds), and a wall top seen only from below is only a lower bound.

### What the 3-D map costs

Measured, 3 drones, 200 ticks, seed 0, one core. `VOX_RES` sets the voxel edge, `DELTA_CAP` the per-broadcast delta cap.

| voxel | map memory / drone | mesh bytes / tick | airtime | end-to-end delivery | latency mean / p95 | pose error | elevation median abs | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 m | 1.84 MB | 58 kB | 0.44 | 0.76 | 35 / 92 ms | 6.61 m | 1.50 m | 0.31 |
| 1.0 m | 0.23 MB | 25 kB | 0.20 | 0.59 | 28 / 70 ms | 8.66 m | 6.19 m | 0.26 |

Gossip is workable at 1.0 m and not at 0.5 m: the 0.5 m map sends about 1200 changed voxels per tick per drone, which is 44 % of the channel with 26 % frame loss, and capping the delta just drops map updates instead of shrinking them. At 1.0 m the delta is 270 to 590 voxels and airtime is 20 %.

### Vector export

`python3 export.py ply 300 0` and `python3 export.py obj 300 0` write `docs/map.ply` and `docs/map.obj` from the fused map. At 0.5 m voxels and 300 ticks: PLY 36,000 points, 0.43 MB, under 0.1 s; OBJ 57,519 vertices, 61,090 quads, 2.81 MB, 0.38 s to build and write, on top of about 9 s of simulation. The geometry is axis-aligned cubes on the voxel lattice, only exposed faces, so it is a vector file and not a surface reconstruction.

**Accuracy is the open problem.** See the open defects in `ASSUMPTIONS.md`: cross-frame alignment lands on 1 of 3 drones, pose error is 6.6 to 8.7 m, and elevation error is 1.5 to 6.2 m. That is nowhere near a survey deliverable, where centimetres matter.
- SLAM is now x, y plus a z offset. Steep returns (ground, roofs) are compared with map elevations; shallow returns (wall faces) are scored against map relief. A barometer with a drifting bias supplies z.
- Alignment of maps from unknown frames: FFT cross-correlation of the relief layers for x, y; median ground-height difference for z. Each drone's frame also has an unknown z datum (up to 2 m).
- Fusion at the ground station keeps the highest occupied voxel per column and the largest hit count per voxel (conservative for flight, not Bayesian).

### 2. Flight controller
Cascade: position P, velocity PI, acceleration, tilt (first-order attitude lag, rate and angle limited), thrust lag vertically, aerodynamic drag, steady wind plus Ornstein-Uhlenbeck gusts, yaw rate limit. Limits: 2.4 m/s, 3 m/s^2, 1.5 m/s climb, 0.35 rad tilt, 90 deg/s yaw. The controller sees the SLAM estimate and a noisy velocity, not truth.

Measured (`python3 experiments.py`, `docs/experiments.txt`):
- 8 m step, perfect state: rise 2.8 s, **5.3 % overshoot, 2 % settling 6.3 s** (with wind 7.8 % and 8.3 s). A 2 m step overshoots 27 % and settles in 8.5 s.
- 16 m square, 2.5 m pure-pursuit lookahead, wind: cross-track RMS 0.17 m, max 1.06 m, 30 s a lap; with 0.05 m/sqrt(s) random-walk error added to the position the controller sees: 0.25 m RMS.

### 3. Radio channel
Log-distance path loss (exponent 3.2), shadow fading, single knife-edge diffraction over the worst terrain or structure point on the line between antennas (capped at 45 dB), SNR to frame success by logistic, 100 byte frames with up to 3 tries, latency from airtime plus processing plus exponential jitter. Gossip with TTL and the application-level task retry and acknowledgement are unchanged.

## Results (3 drones, 500 ticks = 250 s, 4 seeds, unknown start frames; `docs/results_3d_500_ticks.txt`)

| config | pose err xy | pose err z | coverage (min to max) | elev. median abs err | obstacle IoU | collisions (episodes, 4 seeds) |
|---|---|---|---|---|---|---|
| dead reckoning | 1.97 m | 0.83 m | 0.49 (0.39 to 0.58) | 0.49 m | 0.204 | 5 |
| scan-matching SLAM | 1.44 m | 0.87 m | 0.43 (0.42 to 0.45) | 0.17 m | 0.199 | 38 |
| SLAM + loop closure | 1.47 m | 0.97 m | 0.44 (0.42 to 0.46) | 0.64 m | 0.187 | 37 |
| loop, kinematic movement (no controller) | 1.26 m | 0.77 m | 0.45 (0.39 to 0.52) | 0.38 m | 0.204 | 9 |
| loop, flat terrain (obstacles keep height) | 1.24 m | 0.37 m | 0.50 (0.47 to 0.52) | 0.24 m | 0.267 | 19 |
| loop, radio ignores terrain | 1.51 m | 0.70 m | 0.68 (0.53 to 0.81) | 0.44 m | 0.155 | 10 |

Elevation RMSE is 4.5 to 5.0 m in every config. It is dominated by wall edges that are registered a cell or two off and by walls taller than the ceiling whose tops cannot be measured (heights are compared clipped at the 16 m ceiling); the median is the more honest summary.

**How much of the pose error is control and how much is SLAM.** Pooled over drones, own frame: cross-track error against the planned path is 0.18 m RMS as the controller sees it (that is control alone) and 0.92 m RMS in truth; SLAM position error is 1.32 m RMS. Control error is about 2 % of the SLAM error's variance, so SLAM and odometry drift dominate. Replacing the controller with kinematic motion lowered the SLAM error from 1.32 to 1.10 m (4 seeds, no confidence interval, so treat the 0.2 m as suggestive).

**Radio, with and without terrain in the way** (`loop` versus `loop-nolos`):

| | terrain and structure block the line | path loss only |
|---|---|---|
| end-to-end delivery (every original message to every node) | 0.41 | 0.95 |
| state / map-delta delivery | 0.41 / 0.40 | 0.96 / 0.88 |
| latency mean / p95 | 28 / 74 ms | 30 / 76 ms |
| telemetry sent per tick (all attempts) | 8.5 kB | 13.9 kB |
| airtime used | 8 % | 14 % |
| mean coverage at 500 ticks | 0.44 | 0.68 |

Blocking lowers volume because fewer packets are forwarded, not because the swarm shares less per packet: drones that cannot hear each other do not merge maps, so coverage drops by a third. One-hop numbers from `experiments.py`: at 10 m with drones 5 m above ground, 66 % of random placements had more than 3 dB of diffraction loss and a state packet got through 36 % of the time (100 % in open air); at 30 m a 4 kB map delta got through 1 % of the time with terrain and 73 % in the open.

## Which of the three is solid and which is thin
- **Controls: solid as a model, thin as evidence.** The step response, limits and tracking numbers are measured on the simulated plant and match the design. Nothing is identified from a real airframe, and the controller is never exposed to modelling error.
- **Radio: solid as a mechanism, thin on the numbers.** The model is physically structured (path loss, knife-edge, frame success, ARQ) and the terrain effect is large and consistent across seeds. Every constant is assumed, and there is no channel contention, so airtime is counted but delays nothing.
- **Z and terrain: thinnest.** Mapping and alignment work, but the SLAM gain is modest and z is not corrected by scan matching (z error 0.87 m with SLAM versus 0.83 m dead reckoning; it only gets better, 0.37 m, when the terrain is flat). Walls taller than the ceiling cannot be measured. Collisions are not rare: 38 episodes in 4 seeds with SLAM, mostly drones rubbing a tall wall after pose error. Coverage at 250 s is 0.43 to 0.5, lower than the old flat model's 0.6.

## Worse than before
- Coverage fell from about 0.6 (flat 2-D) to 0.43 to 0.5, mostly from radio blocking (0.68 without it) and from drones that stop to climb.
- SLAM pose error is not comparable to the old 2-D number (1.5 to 1.7 m); the world is harder and most of the scene is smooth ground that constrains x and y weakly. SLAM still beats dead reckoning on x and y (1.44 versus 1.97 m) but loop closure no longer helps (1.47 m).
- Collisions did not exist before; now they happen.
- Alignment error in x, y is 0.64 m with SLAM (was 0.31 m).

![2-D operator view](docs/viewer.png)
![3-D view, desktop fallback](docs/xr_desktop_fallback.png)

## Capture client

`/` is a 2-D top-down projection of the fused map. It drops z: the colour is the highest surface seen in each cell, so a 2 m box and a 20 m wall differ only by colour, and drone altitude is a number beside the name. Red dashed links are blocked by terrain or structure. `/xr.html` is a three.js scene (vendored, MIT) with the fused height field as columns coloured by height (capped at 20 m for display), tracks with trails at altitude, links, targets and the ground station marker. Desktop: drag to orbit, wheel to zoom, click the table to task the selected drone, keys 0/1/2 select, `t` toggles ground truth. The "Enter VR" button appears only when the browser reports `immersive-vr`. In a headset session, trigger tasks the selected drone to where the controller ray hits the table, squeeze cycles drones.

The WebXR session code path has **not been run on a headset or emulator**; only the desktop 3-D view was rendered (software GL, screenshot above). Tasking sends x and y only; the drone picks its own altitude.

## Layout

    swarm/world.py     height field, obstacles, 3-D lidar, line-of-sight geometry
    swarm/dynamics.py  quadrotor plant, cascade controller, step response and waypoint tests
    swarm/slam.py      3-D voxel occupancy map, scan-to-map matching (x, y, z offset)
    export.py          fused map to OBJ or PLY
    swarm/align.py     FFT cross-correlation of relief plus height offset
    swarm/drone.py     odometry and barometer noise, terrain-following flight, frontier exploration, loop closure, telemetry
    swarm/mesh.py      radio channel and gossip mesh
    swarm/gcs.py       ground station: voxel fusion and tasking with retry
    swarm/sim.py       wiring and metrics
    swarm/server.py    live sim + ground station API + static viewer
    experiments.py     controller and radio characterisation
    viewer/            2-D client, 3-D/WebXR client, vendored three.js

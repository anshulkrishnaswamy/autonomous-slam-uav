# autonomous-slam-uav

A single-UAV pipeline from physical reality to a 3-D vector file, in three layers that meet in one picture:

1. **UAV autonomy and SLAM over a 3-D world**: terrain, obstacles with height, flight dynamics and a cascade controller, a 3-D voxel map, scan matching and loop closure (`swarm/world.py`, `swarm/dynamics.py`, `swarm/drone.py`, `swarm/slam.py`, `swarm/align.py`)
2. **Telemetry mesh** over a simulated radio channel with path loss, terrain line of sight, packet loss, latency and jitter (`swarm/mesh.py`, `swarm/gcs.py`)
3. **Capture client** in the browser: the live picture, a 2-D projection (`viewer/index.html`) and a 3-D / WebXR scene (`viewer/xr.html`), plus OBJ and PLY export of the map (`export.py`)

The product is a pipeline from physical reality to a 3-D vector file: an aircraft flies a site, builds a map of it, and the ground station hands back a mesh file for an architectural survey, a damage assessment or a reconstruction. How the map is built is implementation detail; the picture and the exported file are the deliverable.

Everything here is **simulated**. See `ASSUMPTIONS.md` before quoting any number.

## Run

    python3 -m unittest discover -s tests -t .     # 13 tests, ~15 s
    python3 run_headless.py 500 4 dr slam loop     # compare configs over 4 seeds (about 45 s per config)
    python3 experiments.py                         # step response, waypoint tracking, link budget (2 s)
    python3 -m swarm.server                        # then open http://127.0.0.1:8765/

Needs Python 3 and numpy. The server uses only the standard library. In the viewer: click the map to task the aircraft (keys 0/1/2 select), "toggle truth" overlays simulator ground truth. Tasks travel over the lossy radio and are re-sent until the aircraft's telemetry acknowledges them.

## What changed: z axis, terrain, controller, radio

### 1. World and mapping in 3-D
- World: a 50 m x 35 m height field (0 to about 9 m of terrain: slope, undulation, a 7 m north-south ridge with a saddle, two hills) with obstacles that stand on it. Obstacles are 4.5 m, 6 m, 8 m and 9 m (the aircraft can climb over these), and 18 to 20 m walls and pillars (above the 16 m flight ceiling, so they block). The aircraft flies at altitude, follows the terrain with 2.5 m clearance, and climbs to cross anything it can overfly.
- Lidar: 72 azimuths x 12 elevations from -70 to +18 degrees, 14 m range, so it sees terrain below and structure above. Adjacent downward beams that land on the same smooth surface are interpolated so ground is covered between lidar rings.
- **Map: a 3-D voxel occupancy grid**, 0.5 m default voxel edge, a hit count per voxel, occupied at 2 hits (`swarm/slam.py`). This replaced a 2.5-D elevation map: an elevation map cannot become a vector file, because it throws away everything that is not a top surface. What the voxel grid still cannot do: it is hit-count only, so it never marks space as free (no carving, no log-odds), and a wall top seen only from below is only a lower bound.

### What the 3-D map costs

Measured, 200 ticks, seed 0, one core. Configuration and measurement conditions are in `ASSUMPTIONS.md`. `VOX_RES` sets the voxel edge, `DELTA_CAP` the per-broadcast delta cap.

| voxel | map memory | mesh bytes / tick | airtime | end-to-end delivery | latency mean / p95 | pose error | elevation median abs | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 m, 4000-voxel cap | 1.94 MB | 78 kB | 0.62 | 0.82 | 35 / 95 ms | 0.56 m | 0.32 m | 0.39 |
| 0.5 m, 1000-voxel cap | 1.94 MB | 52 kB | 0.42 | 0.83 | 33 / 80 ms | 1.16 m | 0.38 m | 0.41 |
| 0.5 m, 500-voxel cap | 1.94 MB | 26 kB | 0.21 | 0.69 | 29 / 74 ms | 1.11 m | 0.26 m | 0.35 |
| 1.0 m, 4000-voxel cap | 0.33 MB | 44 kB | 0.39 | 1.00 | 28 / 76 ms | 0.60 m | 0.49 m | 0.35 |
| 1.0 m, 1000-voxel cap | 0.33 MB | 38 kB | 0.32 | 0.83 | 28 / 69 ms | 0.86 m | 0.54 m | 0.35 |

Runtime is 30 ms per tick at 0.5 m voxels and 23 ms at 1.0 m for the whole simulation on one core.

Gossip is workable at 1.0 m without any cap: the map changes by about 680 voxels per tick, 39 % airtime, and every map message arrives. At 0.5 m the map changes by about 1600 voxels per tick and the mesh runs at 62 % airtime with 19 % frame loss; capping the delta at 1000 voxels brings airtime to 42 % and delivery to 0.83, at a cost in pose error (0.56 to 1.16 m) because the cap drops updates rather than compressing them.

Scan matching does not run on the occupied voxels directly: it runs on a cell-resolution top surface built from the same hit points, with points interpolated between neighbouring elevation beams so the ground is covered between lidar rings. The voxel grid is the map that gets fused, gossiped and exported; the cell projection is the layer the matcher reads.

### Vector export

`python3 export.py ply 300 0` and `python3 export.py obj 300 0` write `docs/map.ply` and `docs/map.obj` from the fused map. At 0.5 m voxels and 300 ticks: PLY 28,253 points, 0.34 MB, under 0.1 s; OBJ 37,338 vertices, 39,278 quads, 1.80 MB, 0.24 s to build and write, on top of about 10 s of simulation. The geometry is axis-aligned cubes on the voxel lattice, only exposed faces, so it is a vector file and not a surface reconstruction.

**Accuracy is the open problem.** Across four seeds at 0.5 m voxels, pose error is 0.56 to 1.52 m (mean 0.92) and the median absolute elevation error on the aligned area is 0.32 to 1.01 m; the 2.5-D elevation map this replaced scored 1.13 to 1.50 m (mean 1.29) and 0.10 to 0.22 m. So horizontal pose is now as good as it was and elevation is three to five times worse, because the fused surface is quantised to 0.5 m voxels and a voxel needs two hits to count as occupied. Neither number is a survey: at metres, this is a reconstruction you can look at, not a deliverable where centimetres matter. `ASSUMPTIONS.md` lists the open defects.

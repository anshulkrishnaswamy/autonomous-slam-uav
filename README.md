# autonomous-slam-uav

Distributed UAV swarm with three layers that meet in one picture:

1. **Swarm autonomy and multi-drone SLAM** over a 3-D world: terrain, obstacles with height, flight dynamics and a cascade controller (`swarm/world.py`, `swarm/dynamics.py`, `swarm/drone.py`, `swarm/slam.py`, `swarm/align.py`)
2. **Telemetry mesh** over a simulated radio channel with path loss, terrain line of sight, packet loss, latency and jitter (`swarm/mesh.py`, `swarm/gcs.py`)
3. **Capture client** in the browser: the fused picture, a 2-D projection (`viewer/index.html`) and a 3-D / WebXR scene (`viewer/xr.html`), plus OBJ and PLY export of the fused map (`export.py`)

The product is a pipeline from physical reality to a 3-D vector file: a swarm flies a site, builds one shared map, and the ground station hands back a mesh file for an architectural survey, a damage assessment or a reconstruction. The swarm and its mesh are implementation detail; the fused picture and the exported file are the deliverable.

Everything here is **simulated**. See `ASSUMPTIONS.md` before quoting any number.

**Branch note:** the swarm work lives on `main`. This branch adds the single-aircraft survey line described at the end of this file. The voxel grid on `main` is a provisional internal representation, not a product.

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
| 0.5 m, 4000-voxel cap | 1.94 MB | 78 kB | 0.62 | 0.82 | 35 / 95 ms | 0.56 m | 0.32 m | 0.39 |
| 0.5 m, 1000-voxel cap | 1.94 MB | 52 kB | 0.42 | 0.83 | 33 / 80 ms | 1.16 m | 0.38 m | 0.41 |
| 0.5 m, 500-voxel cap | 1.94 MB | 26 kB | 0.21 | 0.69 | 29 / 74 ms | 1.11 m | 0.26 m | 0.35 |
| 1.0 m, 4000-voxel cap | 0.33 MB | 44 kB | 0.39 | 1.00 | 28 / 76 ms | 0.60 m | 0.49 m | 0.35 |
| 1.0 m, 1000-voxel cap | 0.33 MB | 38 kB | 0.32 | 0.83 | 28 / 69 ms | 0.86 m | 0.54 m | 0.35 |

Runtime is 30 ms per tick at 0.5 m voxels and 23 ms at 1.0 m for the whole three-drone simulation on one core.

Gossip is workable at 1.0 m without any cap: the map changes by about 680 voxels per tick per drone, 39 % airtime, and every map message arrives. At 0.5 m the map changes by about 1600 voxels per tick and the mesh runs at 62 % airtime with 19 % frame loss; capping the delta at 1000 voxels brings airtime to 42 % and delivery to 0.83, at a cost in pose error (0.56 to 1.16 m) because the cap drops updates rather than compressing them.

Scan matching does not run on the occupied voxels directly: it runs on a cell-resolution top surface built from the same hit points, with points interpolated between neighbouring elevation beams so the ground is covered between lidar rings. The voxel grid is the map that gets fused, gossiped and exported; the cell projection is the layer the matcher and the cross-drone alignment read.

### Vector export

`python3 export.py ply 300 0` and `python3 export.py obj 300 0` write `docs/map.ply` and `docs/map.obj` from the fused map. At 0.5 m voxels and 300 ticks: PLY 28,253 points, 0.34 MB, under 0.1 s; OBJ 37,338 vertices, 39,278 quads, 1.80 MB, 0.24 s to build and write, on top of about 10 s of simulation. The geometry is axis-aligned cubes on the voxel lattice, only exposed faces, so it is a vector file and not a surface reconstruction.

**Accuracy is the open problem.** Across four seeds at 0.5 m voxels, pose error is 0.56 to 1.52 m (mean 0.92) and the median absolute elevation error on the aligned area is 0.32 to 1.01 m; the 2.5-D elevation map this replaced scored 1.13 to 1.50 m (mean 1.29) and 0.10 to 0.22 m. So horizontal pose is now as good as it was and elevation is three to five times worse, because the fused surface is quantised to 0.5 m voxels and a voxel needs two hits to count as occupied. Neither number is a survey: at metres, this is a reconstruction you can look at, not a deliverable where centimetres matter. `ASSUMPTIONS.md` lists the open defects.

## Survey branch: one aircraft, a camera, a 3-D file

This branch is a different product from the swarm on `main`. One aircraft, no ranging sensor, one
job: fly a multi-pass survey, reconstruct the site from the imagery, hand back a 3-D file.

**What is real here.** A camera model with field of view, resolution, ground sample distance against
altitude and tilt, ground footprint and frame overlap (`swarm/camera.py`). A five-pass mission: two
nadir passes at 25 m and 40 m and three oblique passes at 35 degrees from three headings
(`swarm/mission.py`). A sensor set that a survey aircraft actually carries, fused by a Kalman filter:
20 Hz IMU, 1 Hz GNSS at 1.5 m horizontal, a barometer, and visual odometry (`swarm/fusion.py`). Real
feature-based visual odometry: Harris corners, normalised cross-correlation matching with a ratio
test, and the eight-point algorithm inside RANSAC with Sampson-distance scoring (`swarm/vision.py`).
Collect first, reconstruct afterwards (`swarm/reconstruct.py`).

**What is approximation, and is labelled that way.** There is no multi-view stereo: every frame
already carries a range per pixel from the render, so the reconstruction back-projects known depths
instead of matching pixels to recover them. There is no bundle adjustment: the poses come from the
sensor fusion and are never refined against the imagery. The image the detector runs on is a shading
render of the true geometry with a procedural texture, not a photograph, so it has texture where a
real camera would see a blank wall. The translation from two views is monocular and therefore
scale-free; the scale is taken from the fused GNSS position.

This is depth-and-pose fusion with real visual odometry, not photogrammetry. Calling it
photogrammetry would be a lie.

### The mission, measured

| pass | altitude AGL | GSD | frames | forward overlap |
| --- | --- | --- | --- | --- |
| nadir-25m | 22.3 m | 6.8 mm | 42 | 0.70 |
| nadir-40m | 37.2 m | 11.4 mm | 28 | 0.75 |
| oblique-25m-x+ | 23.6 m | 7.2 mm | 40 | 0.74 |
| oblique-25m-x- | 22.8 m | 7.0 mm | 41 | 0.75 |
| oblique-30m-y+ | 27.5 m | 8.4 mm | 26 | 0.75 |

One mission is 318 s of flight, 636 ticks, 177 frames, and 8 s of wall clock to collect on one core.

### Sensor ablation, and what fusion is worth

Same mission, same seed, each sensor set ablated. Pose error is against ground truth; surface error is
the reconstructed top surface against the world's true surface, over the site interior.

| pose source | pose error mean / max (seeds 0, 1) | surface p50 / p90, all cells | surface p50 / p90, mixed columns dropped † | cells dropped | mission completed |
| --- | --- | --- | --- | --- | --- |
| ground truth | 0.00 / 0.00, 0.00 / 0.00 m | 0.27 / 9.12, 0.27 / 9.06 m | 0.24 / 0.47 m | 0.25 | yes, 636 ticks |
| IMU only | 55.80 / 58.94, 50.97 / 58.94 m | 7.26 / 22.85, 4.13 / 20.79 m | 8.84 / 20.68, 1.06 / 8.14 m | 0.72 to 0.94 | no, diverged |
| IMU + GNSS + baro | 1.31 / 3.20, 1.18 / 3.28 m | 9.41 / 20.38, 13.56 / 21.39 m | 0.67 / 1.20, 1.05 / 1.54 m | 0.90 to 0.96 | yes, 638 ticks |
| IMU + GNSS + baro + visual odometry | 15.01 / 48.66, 13.99 / 49.18 m | 10.97 / 20.86, 12.54 / 20.85 m | 2.69 / 22.15, 2.11 / 20.33 m | 0.98 | no, 1200 ticks |

† Measured only on the cells that survive the filter. Against ground truth poses it keeps 75 % of
cells, but at 1.3 m pose error it keeps just 4 to 10 %, so the IMU + GNSS and visual-odometry rows in
that column describe a small, favourably selected part of the site and should be read that way, not as
the accuracy of the reconstruction.

The visual-odometry regression holds on both seeds, so it is not one bad draw.

Two results worth stating plainly. GNSS is what makes the mission flyable at all: without it the
estimate diverges and the aircraft chases it off the site. And visual odometry as implemented here
makes the pose *worse*, not better, which is why it is not the default anywhere else in this repo:
221 of 249 frame pairs were accepted with a median inlier ratio of 0.85, so the matching works, but a
nadir view of near-planar ground is a degenerate case for the eight-point algorithm, the translation
direction needs GNSS to disambiguate its sign, and its scale comes from the very estimate it is meant
to correct. That is a real finding, not a bug I am hiding: fixing it needs depth triangulated from the
imagery and a joint optimisation over all frames, which is the bundle adjustment this does not have.

### Where the long tail comes from, and what fixes it

Against ground truth poses the reconstructed surface has a median cell error of 0.27 m and a 90th
percentile of 9.12 m. Classified by cell: flat ground away from structure sits at p50 0.26 m, structure
edges at p50 0.64 m with p90 16.9 m, and every one of those tail cells is a column whose points span
more than 1.5 m of height. That is the whole cause: at a structure edge a 0.25 m column holds both
ground and wall, and a height field cannot say that, so its top jumps to the wall.

Dropping those columns, and any cell seen by fewer than five frames, takes the ground-truth surface to
p50 0.24 m and p90 0.47 m. The cost is 25 % of the cells, and the cells it costs are exactly the
structure edges, so this is a fix for a metric and not for the product: a real deliverable needs a mesh
with vertical faces rather than a height field. With a 1.3 m pose error the same filter drops 90 to 96 %
of cells, which is the honest reading of what pose error does: it smears every column.

### The exported mesh

```
python3 survey_run.py export        # writes docs/survey_mesh.obj from one mission
```

The column mesh for seed 0 with ground truth poses: 168,272 vertices, 42,068 faces of which 14,417 are
vertical wall faces, 4.83 MB, written in 0.4 s. Renders of the same reconstruction are in `docs/`:
`render_before_heightfield.png` and `render_after_mesh.png` are the same site from the same camera,
the first built from cell tops only (the height field) and the second from the column mesh.

### Results, four seeds

Near-surface error per cell, split into flat ground and structure edges. For the column mesh the error
is scored against the nearer of the column's two surfaces, because that is what the representation
carries; the height field can only offer its top. Every number is a simulated benchmark, not a field
survey.

| pose source | pose error, range over 4 seeds | flat p50 (range) | flat p90 (range) | edge p50 (range) | edge p90 (range) | site covered |
| --- | --- | --- | --- | --- | --- | --- |
| ground truth | 0.00 m | 0.20 m (0.20 to 0.20) | 0.29 to 0.30 m | 0.18 m (0.18 to 0.18) | 0.41 m (0.41 to 0.41) | 100 % |
| IMU only | 37.6 to 55.8 m | 0.58 to 10.23 m | 2.45 to 35.49 m | 2.26 to 29.22 m | 11.88 to 43.19 m | 26 to 79 % |
| IMU + GNSS + baro | 1.16 to 1.31 m | 0.93 to 1.28 m | 2.87 to 3.91 m | 1.45 to 2.62 m | 5.62 to 8.24 m | 100 % |
| IMU + GNSS + baro + visual odometry | 13.94 to 15.01 m | 3.19 to 4.89 m | 8.69 to 14.28 m | 4.23 to 4.99 m | 11.10 to 13.08 m | 99.7 to 100 % |

Site covered is the share of the 25,344-cell reference grid that the run actually reached. The IMU-only
missions diverged, flew to the tick cap and covered only 26 to 79 % of the site, so their errors are
measured on the part the aircraft happened to reach, not on the whole site.

The height field reports on 74.7 % of cells because it has to drop the mixed columns; the column mesh
keeps all of them. That is the trade the vertical faces buy: 25 % more of the site, with the edge p90
down from 16.94 m to 0.41 m against ground truth poses. The visual-odometry regression holds on all
four seeds.

### Does multi-pass pay?

The plan flies five passes. Reconstructed six ways from the same frames, scored the same way, seeds 0 to 2
(`python3 survey_passes.py`, `docs/pass_refine.json`). Near-surface error per cell in metres, range over
the three seeds. Every number is a simulated benchmark.

| reconstruction | flat p50 / p90, truth poses | flat p50 / p90, IMU + GNSS | edge p50 / p90, truth poses | edge p50 / p90, IMU + GNSS |
| --- | --- | --- | --- | --- |
| single pass, 25 m nadir only | 0.12 / 0.18 | 0.28 to 0.33 / 0.72 to 0.79 | 0.12 / 2.74 to 3.91 | 0.54 to 0.64 / 9.39 to 14.46 |
| pooled, what this branch ships | 0.19 to 0.20 / 0.29 | 0.82 to 0.98 / 2.71 to 2.78 | 0.18 / 0.39 to 0.40 | 1.20 to 2.12 / 5.37 to 7.41 |
| median fuse | 0.12 / 0.17 | 0.37 to 0.49 / 0.86 to 1.59 | 0.10 to 0.11 / 0.43 to 0.49 | 0.66 to 1.48 / 5.98 to 12.03 |
| per-pass rigid refinement, then pooled | 0.23 to 0.24 / 0.39 to 0.46 | 0.83 to 1.09 / 2.65 to 2.92 | 0.21 to 0.22 / 0.75 to 0.88 | 1.40 to 2.02 / 6.05 to 7.32 |
| per-pass rigid refinement, then median | 0.11 / 0.18 to 0.19 | 0.39 to 0.41 / 1.01 to 1.47 | 0.11 to 0.12 / 0.62 to 0.83 | 0.76 to 1.48 / 8.34 to 12.55 |

With exact poses the extra passes pay, and the fusion has to be the median one: flat 0.12 m and edge p90
0.43 to 0.49 m against 2.74 to 3.91 m for a single nadir pass. The wall faces are what the oblique passes
buy, and a per-pass surface with a median across passes keeps one bad pass from dragging a column the way
pooling every point does.

With the pose error a survey aircraft actually has (1.16 to 1.31 m) none of the six beats the single pass
on flat ground, and most of the edge gain goes with it. Rigid per-pass refinement does not rescue it: it
moves the flat numbers by centimetres, sometimes backwards. The reason is measured in the same run. A
single pass does not agree with itself: split each pass in time and align the two halves, and at 1.3 m
pose error the halves disagree by 1.0 to 10.0 m (5.1 to 10.0 m on the oblique passes) against 0 to 3.0 m
with ground truth poses. The disagreement between passes is smaller than the drift inside one pass, so no
per-pass rigid transform can bring the passes into agreement.

That leaves frame-by-frame pose refinement, and it needs something this pipeline does not have:
correspondences between frames. Depth here comes from the render, not from multi-view stereo, so there is
nothing to optimise against yet. Until then, the four-seed table above is the pooled variant and its flat
numbers carry the cost described here.

### Where this still fails

- Thin structures: a wall one cell wide is reconstructed as a one-cell fin, and its thickness is the voxel size, not the real wall.
- Glass, water and anything transparent or specular: not modelled at all, so a glazed facade simply is not there.
- Moving objects and people: the reconstruction averages them into the surface, and there is no outlier rejection across frames.
- Textureless surfaces: the render always has procedural texture. A real camera on a blank painted wall gives the corner detector nothing, and this benchmark cannot show that failure.
- Undersides, overhangs, doorways and interiors: a height-field-plus-vertical-face mesh cannot represent a surface it cannot see from above or from the side.
- Depth comes from the render, not from multi-view stereo, and the poses are never refined by bundle adjustment. Both would change the numbers.
- One synthetic site, four seeds. No field data, no RTK ground control, no independent check against a surveyed model.

### The 3-D file

`python3 survey_run.py dev 1` flies the mission, reconstructs it, and writes the surface. For the
fused-pose run: 3.4 M points, a PLY of 65.6 MB, and a triangulated OBJ of 1.31 MB with 28,522
vertices and 28,065 quads. Export takes 0.1 s; reconstruction takes 0.5 to 1.4 s.


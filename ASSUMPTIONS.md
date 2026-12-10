# Assumptions and status

Tags: [SIM] simulated, [ASSUMED] taken as given, [STUB] not implemented, [OPEN] known defect, [UNTESTED] written but not run.

## What is real in the code
- Elevation mapping, scan-to-map matching, frontier exploration with terrain-following altitude, flight dynamics with a cascade controller, a channel-model radio with gossip, tasking with acknowledgement and retry, operator fusion, metrics: all run and are covered by `tests/` (13 tests).

## World and sensing
- [SIM] World is a 50 m x 35 m height field: terrain 0 to about 9 m (slope, undulation, a 7 m ridge with a saddle, two hills) plus obstacles standing on it. Heights are invented, not surveyed.
- [SIM] Obstacles of 4.5 to 9 m can be overflown. Walls and pillars of 18 to 30 m exceed the 16 m geofence ceiling and always block.
- [ASSUMED] No overhangs, bridges or vegetation: every cell has exactly one surface height. This is what makes a 2.5-D map sufficient.
- [SIM] Lidar: 72 x 12 beams, -70 to +18 degrees, 14 m range, 5 cm Gaussian range noise, no dropouts, no dynamic obstacles, no motion distortion. It is 360 degrees and compass-referenced, so yaw and tilt do not affect it. Beam interpolation fills ground between rings.
- [SIM] Odometry: measured displacement with 3 % scale noise, a slowly drifting heading bias and 3 cm per tick noise. This is better than the old 2-D commanded-motion model, so dead reckoning drifts less than before.
- [SIM] Barometer: bias random walk (5 cm per tick, one sigma), 5 cm noise. Each drone has its own unknown z datum (up to 2 m).
- [ASSUMED] Yaw is known (compass) in every frame; frames differ by x, y translation and a z datum only. Relative rotation is not estimated.
- [ASSUMED] Geofence ceiling 16 m in a drone's own z frame; vertical clearance 2.5 m.

## Map and SLAM
- [ASSUMED] 2.5-D elevation map (see README for why). The top of a wall seen only from below is a lower bound; planning adds an altitude margin for tall, wall-like cells.
- [SIM] Scan matching searches +-0.2 m in x and y. Wall-face returns are scored against map relief; ground returns against map elevation at one tenth of the weight. On smooth ground the x and y constraint is weak by construction.
- [OPEN] z correction by scan matching does not measurably beat the barometer (0.87 m versus 0.83 m dead reckoning).
- [SIM] Loop closure is translation-only: match against the local map of an old pose, linear least-squares pose graph in x and y, map rebuild. At most one attempt per 40 ticks, about 1.5 closures per 500-tick run, no measurable gain in this world.
- [SIM] Peer maps are kept apart and merged into a drone's planning view only after FFT alignment passes a score and peak-ratio test. Alignment resolution is one cell (0.5 m); z offset is the median ground-height difference.
- [SIM] Fusion at the operator keeps the tallest aligned observation per cell. It is not Bayesian.
- [ASSUMED] The operator picture uses the first drone to report as its reference frame. The operator marker and link lines are drawn from simulator geometry, not estimates.
- [SIM] Metrics compare against simulator truth. Elevation error compares heights clipped at the 16 m ceiling.

## Flight dynamics and control
- [SIM] Plant: tilt with first-order lag (0.4 s), rate limit 3 rad/s, angle limit 0.35 rad, thrust lag 0.15 s, drag 0.3 per s, steady wind (0.7 m/s sigma per axis) plus OU gusts (0.55 m/s, 3 s). Constants are not identified from any airframe.
- [SIM] Controller: position P (1.6), velocity PI (2.2, 0.25), speed 2.4 m/s, acceleration 3 m/s^2, climb 1.5 m/s, yaw rate 90 deg/s. Gains were tuned by hand on a step response.
- [ASSUMED] The controller uses the SLAM estimate for position and a noisy true velocity (4 cm/s) for the velocity loop. Velocity is not estimated from sensors.
- [STUB] No motor model, battery sag, attitude estimation, sensor latency, actuator saturation beyond the stated limits, or PX4 / ArduPilot integration. Yaw is flown but does not change sensing.
- [SIM] Collisions are checked against the true surface each 50 ms step; a horizontal hit reverts the move, a ground hit lifts the drone. They are counted per episode.

## Radio
- [ASSUMED] 2.4 GHz, 10 dBm, -90 dBm noise floor, path loss 40 dB at 1 m with exponent 3.2, 3 dB slow shadowing, 2 dB per-frame fading, logistic frame success centred at 10 dB SNR, 100 byte frames, 3 tries, 2 Mb/s, 5 ms processing, 15 ms mean jitter.
- [SIM] Terrain and structure block the link by single knife-edge diffraction over the worst point on the straight line, capped at 45 dB. Real terrain adds multiple edges, reflections and vegetation loss; it is one edge here.
- [STUB] No channel contention, collisions or hidden nodes: airtime is counted (8 to 14 % utilisation) but never delays or drops anything.
- [STUB] No authentication or encryption on the mesh.
- [SIM] Gossip with TTL 3; task messages TTL 4 and are re-sent every tick until the drone's state report acknowledges them.

## Not built
- [UNTESTED] WebXR session: the three.js scene and controller handlers exist, but no headset or emulator was available. Only the desktop 3-D fallback was rendered.
- [STUB] The 2-D HUD in index.html stays a yaw-only canvas projection, no head tracking.
- [STUB] Relative rotation between drones, vision-based SLAM, full 6-DoF estimation, tasking with an altitude.

## Open defects

- [OPEN] Multi-pass fusion. Pooling every pass's points into one column makes the top of the column the highest point any pass put there, so flat-ground error grows with the number of passes: 0.20 m p50 against 0.12 m for a single pass at ground truth poses, 0.97 m against 0.29 m at 1.3 m pose error (seeds 0 to 2). A per-pass surface with a median across passes is better than pooling but still does not beat a single pass at realistic pose error. Per-pass rigid refinement does not fix it, because a single pass disagrees with itself by 1.0 to 10.0 m at 1.3 m pose error. Frame-by-frame refinement needs multi-view stereo depth, which this pipeline does not produce. See the multi-pass section of the README and `docs/pass_refine.json`.
- [OPEN] Collisions: 38 episodes in 4 seeds of 500 ticks with SLAM (5 with dead reckoning, 9 with kinematic motion). Mostly drones rubbing a tall wall after pose error. A drone can also hover at the ceiling beside a wall when it has no reachable frontier.
- [OPEN] Coverage at 250 s is 0.43 to 0.5 (0.68 with an unobstructed radio); it was about 0.6 in the flat 2-D model.
- [OPEN] Wall tops above the ceiling cannot be measured; elevation RMSE is 4.5 to 5 m, dominated by wall edges.
- [OPEN] Obstacle IoU is only 0.19 to 0.27.
- [OPEN] Gossip rebroadcast makes telemetry heavy (about 8 to 14 kB per tick for 3 drones). No rate control.
- [OPEN] Matching weights and thresholds were tuned on a handful of seeds, not validated elsewhere. Results use 4 seeds and no confidence intervals.
- [OPEN] A drone that loses its radio link for a long time shows a stale track at the operator (age counter in the viewer).

## 3-D voxel map and vector export (added after the capture/reconstruction reframe)
- [SIM] The map is a 3-D voxel occupancy grid at a 0.5 m default voxel edge, stored as a hit count per voxel (uint8). A voxel counts as occupied at 2 hits. The voxel edge is a multiple of the 0.5 m cell size; the knob quantises, so 0.75 m is not selectable (it becomes 1.0 m).
- [SIM] Occupancy is hit-count only: no free-space carving, no log-odds, no negative updates. Stray returns decay only because 2 hits are needed. This keeps sparse lidar honest but means the map cannot say "this space is empty", which is what a real planner and a real survey export need.
- [SIM] Map memory and gossip are measured per drone at 0.5 m: 1.84 MB of grid, 58 kB per tick over the mesh, 44 % airtime. At 1.0 m: 0.23 MB and 21 to 25 kB per tick, 20 % airtime. Those are the numbers in the README cost table, 200 ticks, seed 0, one core.
- [SIM] Exporter: OBJ (exposed voxel faces, shared vertices) and PLY (occupied voxel centres). At 0.5 m and 300 ticks: PLY 36 k points / 0.43 MB / under 0.1 s; OBJ 57.5 k vertices, 61 k quads, 2.81 MB, 0.38 s to build and write. Geometry is axis-aligned cubes on the voxel lattice: it is a vector file, not a surface reconstruction, and it is not decimated or smoothed.
- [SIM] Scan matching and cross-drone alignment run on a cell-resolution top surface built from every hit point (0.5 m cells), not on the occupied voxels: shallow hits set a surface where no steep hit exists, points are interpolated between neighbouring elevation beams on the same azimuth when both land on one surface (within 7 m and 1.5 m of each other), and one-cell holes are filled from three known neighbours. This is a projection of the same hits, so the matcher sees the same kind of input it saw on the 2.5-D map. The first version of the voxel code fed the matcher only the voxels above the occupancy threshold and dropped the beam interpolation; that alone cost pose error 1.2 to 10.3 m.
- [SIM] Accuracy, four seeds, 200 ticks, 0.5 m voxels: pose error 0.56, 1.52, 0.91, 0.68 m (mean 0.92) and median absolute elevation error 0.32, 1.01, 0.66, 0.46 m. The 2.5-D elevation map scored 1.13 to 1.50 m (mean 1.29) and 0.10 to 0.22 m on the same seeds, so horizontal pose is level with it and elevation is three to five times worse. Obstacle IoU is 0.20 to 0.22, the same as before.
- [OPEN] Elevation error is now the weak number for survey work (0.3 to 1.0 m median). Causes: the fused surface is quantised to the 0.5 m voxel lattice, a voxel needs two hits to count as occupied so faint returns are dropped, and nothing smooths or fits a surface. Centimetres are not reachable in this state.
- [OPEN] Gossip load grew with the denser map: 78 kB per tick at 0.5 m voxels (62 % airtime, 19 % frame loss) and 44 kB at 1.0 m (39 %, 10 %). Capping the delta to 1000 voxels at 0.5 m gives 52 kB, 42 % airtime, delivery 0.83, and costs pose accuracy (0.56 to 1.16 m). No rate control or compression beyond the cap.
- [OPEN] A voxel seen by only one beam never becomes occupied (OCC_T = 2), so the exported map leaves out faint structure. That is deliberate stray rejection, but it means the export under-reports thin features.

## Survey branch: camera, multi-pass, sensor fusion
- [ASSUMED] Camera: 12 MP 4:3 sensor, 63 degree horizontal field of view, about a 24 mm lens. GSD at 25 m altitude is 6.8 mm per pixel, at 40 m it is 11.4 mm.
- [SIM] Frames are rendered by ray casting the world's height field at 160 x 120 pixels, one render pixel per 25 sensor pixels. The depth each pixel carries is what a matching step would have to recover; nothing here recovers it.
- [SIM] The image the corner detector runs on is a shading render of the true geometry with a procedural texture. A real camera sees real texture and also sees textureless surfaces where this always has some.
- [ASSUMED] GNSS 1 Hz at 1.5 m horizontal and 3 m vertical 1-sigma (no RTK), barometer 0.6 m with a wandering bias, IMU 20 Hz with 0.25 m/s^2 noise and a 0.02 m/s^2/sqrt(s) bias walk.
- [SIM] Visual odometry: Harris corners, normalised cross-correlation with a ratio test and mutual-best check, eight-point algorithm in RANSAC (120 iterations, Sampson threshold 0.004). 221 of 249 frame pairs accepted, median inlier ratio 0.85, 24 to 26 matches per pair.
- [OPEN] Visual odometry as implemented degrades the pose estimate: 15.0 m mean error against 1.31 m with IMU and GNSS alone. Causes: a nadir view of near-planar ground is a degenerate configuration for the eight-point algorithm, the translation direction needs the GNSS prior to fix its sign, and the monocular scale is taken from the fused estimate it is supposed to correct. It is off by default in the ablation table for that reason.
- [OPEN] No bundle adjustment and no multi-view stereo. The reconstruction back-projects the depth each render pixel already has and never refines a pose against the imagery. A real pipeline would triangulate those depths and optimise all frames jointly; this is the single largest gap to a real photogrammetry system.
- [OPEN] Surface error has a long tail, and the cause is now known: with ground truth poses the median cell error is 0.27 m and the 90th percentile is 9.12 m, and every tail cell is a column whose points span more than 1.5 m in height, i.e. a structure edge where a 0.25 m column holds ground and wall. Dropping those columns and cells seen by fewer than five frames gives p50 0.24 m and p90 0.47 m, at the cost of 25 % of the cells, which are exactly the structure edges. A height field cannot represent a vertical face; the product needs a mesh with vertical geometry.
- [OPEN] With a 1.3 m pose error (IMU + GNSS) the same filter drops 90 to 96 % of cells, because pose error smears every column past the 1.5 m spread test. The filtered number for those runs is therefore measured on a small, favourably selected part of the site and should be read as such.
- [OPEN] Memory is dominated by the stored frames: 177 frames at 0.4 MB each is about 70 MB, plus a 65.6 MB PLY for 3.4 M points. A longer mission would need streaming or a coarser store.
- [OPEN] Two seeds so far (0 and 1), not the four the sweep calls for. The visual-odometry regression holds on both; the ranges are reported per seed in the README table.
- [OPEN] The flight is a lawnmower plan with no wind compensation in the plan itself and no terrain following: altitude is absolute, so AGL varies from 22 to 38 m and GSD varies with it (6.8 to 11.7 mm).

## Package for the project page
- [SIM] Every figure in this package is a simulated benchmark. The geometry is synthetic, the camera sees a shading render of that geometry, and the depth each frame carries comes from the render rather than from multi-view stereo. Nothing here is measured against a real site, and no number should be read as survey-grade.
- [SIM] Renders are produced by a painter's-algorithm rasteriser in swarm/render.py at 2400 x 1600. The before image uses cell tops only; the after image adds the vertical faces. Both use the same camera. Tops are the mean surface per column with a 3x3 median to remove single-cell spikes, which is a display choice and does not enter any measurement.
- [OPEN] The vertical faces are emitted between neighbouring cell tops, so a face is only as good as the two cells it joins: a wall running diagonally through the grid becomes a staircase of quads rather than a plane.
- [OPEN] Coverage and accuracy are measured on the same synthetic site for every configuration, so the comparison is fair between configurations but says nothing about a different site.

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
- [OPEN] Collisions: 38 episodes in 4 seeds of 500 ticks with SLAM (5 with dead reckoning, 9 with kinematic motion). Mostly drones rubbing a tall wall after pose error. A drone can also hover at the ceiling beside a wall when it has no reachable frontier.
- [OPEN] Coverage at 250 s is 0.43 to 0.5 (0.68 with an unobstructed radio); it was about 0.6 in the flat 2-D model.
- [OPEN] Wall tops above the ceiling cannot be measured; elevation RMSE is 4.5 to 5 m, dominated by wall edges.
- [OPEN] Obstacle IoU is only 0.19 to 0.27.
- [OPEN] Gossip rebroadcast makes telemetry heavy (about 8 to 14 kB per tick for 3 drones). No rate control.
- [OPEN] Matching weights and thresholds were tuned on a handful of seeds, not validated elsewhere. Results use 4 seeds and no confidence intervals.
- [OPEN] A drone that loses its radio link for a long time shows a stale track at the operator (age counter in the viewer).

# Assumptions and status

Tags: [SIM] simulated, [ASSUMED] taken as given, [STUB] not implemented, [OPEN] known defect.

## What is real in the code
- Occupancy mapping, scan-to-map matching, frontier exploration, gossip mesh, tasking with acknowledgement, operator fusion, metrics: all run and are covered by `tests/`.

## Simulated or assumed
- [SIM] World is a fixed 50 m x 35 m 2-D floor plan with walls; no 3-D geometry.
- [SIM] Lidar: 48 beams, 9 m range, 5 cm Gaussian noise. No dropouts, no dynamic obstacles.
- [SIM] Odometry error: 3 % scale noise, per-step position noise, and a slowly drifting heading bias. Values are not fitted to any real vehicle.
- [SIM] Radio: full delivery under 12 m, linear falloff to zero at 25 m, one tick latency per hop, TTL 3 gossip. Not measured from hardware.
- [SIM] Each drone maps in its own frame, offset from the world by an amount it does not know (a few metres, not a multiple of the cell size). Frames are related only through map alignment.
- [ASSUMED] Frames differ by translation only. Yaw is known (compass) in every frame, so relative rotation is not estimated.
- [ASSUMED] The operator picture uses the first drone to report as its reference frame. The operator marker and link lines are drawn from simulator geometry, not estimated.
- [ASSUMED] Yaw is fixed and known (compass). Only x, y are estimated, so this is 2-DoF SLAM, not 6-DoF.
- [SIM] Peer maps are kept apart and merged into a drone's planning view only after FFT alignment passes a score and peak-ratio test. Alignment resolution is one cell (0.5 m).
- [SIM] Fusion at the operator keeps the highest-confidence observation per cell. It is not Bayesian fusion.
- [SIM] Metrics compare against simulator ground truth. Surface IoU scores wall-face cells only, because a lidar sees one face of a wall.

## Not built
- [UNTESTED] WebXR session: the three.js scene and controller handlers exist, but no headset or emulator was available. Only the desktop 3-D fallback was rendered.
- [STUB] The 2-D HUD in index.html stays a yaw-only canvas projection, no head tracking.
- [STUB] Flight dynamics, PX4/ArduPilot or ROS integration, real radio, authentication and encryption on the mesh.
- [STUB] Relative rotation between drones, 3-D mapping, vision-based SLAM.
- [SIM] Loop closure is translation-only: scan-to-local-map matching against old poses, then a linear least-squares pose graph and a map rebuild. At most one attempt per 40 ticks; it finds about 1.7 closures per 500-tick run.

## Open defects
- [OPEN] Coverage plateaus near 0.8 even when no frontier is left (cells behind obstacle inflation); surface IoU stays 0.2 to 0.3.
- [OPEN] Gossip rebroadcast makes telemetry heavy (about 8 MB over 400 ticks for 3 drones). No rate control.
- [OPEN] Scan matching and alignment thresholds were tuned on a handful of seeds, not validated elsewhere.
- [OPEN] Operator track age often reads 30 to 60 ticks: drones out of radio range of the operator relay only through other drones, and delivery is lossy.

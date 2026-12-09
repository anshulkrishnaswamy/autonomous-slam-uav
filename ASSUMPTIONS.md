# Assumptions and status

Tags: [SIM] simulated, [ASSUMED] taken as given, [STUB] not implemented, [OPEN] known defect.

## What is real in the code
- Occupancy mapping, scan-to-map matching, frontier exploration, gossip mesh, tasking with acknowledgement, operator fusion, metrics: all run and are covered by `tests/`.

## Simulated or assumed
- [SIM] World is a fixed 50 m x 35 m 2-D floor plan with walls; no 3-D geometry.
- [SIM] Lidar: 48 beams, 9 m range, 5 cm Gaussian noise. No dropouts, no dynamic obstacles.
- [SIM] Odometry error: 3 % scale noise, per-step position noise, and a slowly drifting heading bias. Values are not fitted to any real vehicle.
- [SIM] Radio: full delivery under 12 m, linear falloff to zero at 25 m, one tick latency per hop, TTL 3 gossip. Not measured from hardware.
- [ASSUMED] All drones start in one shared frame with known start poses. There is no loop closure and no inter-drone relative localisation.
- [ASSUMED] Yaw is fixed and known (compass). Only x, y are estimated, so this is 2-DoF SLAM, not 6-DoF.
- [ASSUMED] Peer maps are adopted only into cells a drone has not observed itself.
- [SIM] Fusion at the operator keeps the highest-confidence observation per cell. It is not Bayesian fusion.
- [SIM] Metrics compare against simulator ground truth. Surface IoU scores wall-face cells only, because a lidar sees one face of a wall.

## Not built
- [STUB] WebXR. The HUD is a 2-D canvas projection from the operator position, yaw only, no head tracking, no headset.
- [STUB] Flight dynamics, PX4/ArduPilot or ROS integration, real radio, authentication and encryption on the mesh.
- [STUB] Loop closure, relative pose between drones, 3-D mapping, vision-based SLAM.

## Open defects
- [OPEN] Exploration can stall: coverage after 400 ticks ranges from 0.17 to 0.83 across seeds.
- [OPEN] Gossip rebroadcast makes telemetry heavy (about 8 MB over 400 ticks for 3 drones). No rate control.
- [OPEN] Scan matching parameters were tuned on four seeds; they are not validated elsewhere.

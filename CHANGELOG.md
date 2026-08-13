## [V12 Support] - 2026-08-13
### Features
- Added the frozen teacher collection helper used by the DiT-MPC V12 runtime fingerprint.
- Added per-environment object-target overrides so collection, observations, rewards, and termination use the same goal.
- Added an opt-in worker-local IsaacLab asset conversion root for read-only, multi-user simulator installations.

### Design Rationale
- DiT-MPC owns reward-bearing H32 serialization; this repository supplies the native Carry environment and teacher setup that produced those transitions.
- Target overrides live in the motion command so every downstream manager reads one consistent world-frame target.
- Asset conversion relocation changes only generated file placement; URDF content and simulator configuration remain unchanged.

### Notes & Caveats
- The trained teacher weights, motion files, collected episodes, and generated robot assets remain external artifacts.
- Changing either support source file invalidates the frozen V12 runtime fingerprint and requires a new dataset lineage.

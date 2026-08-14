## [V13 Goal MLP Support] - 2026-08-15
### Features
- Added the deployable V13 goal observation with a 105D current context,
  strict H15 93D proprio history and H15 9D object history, flattened in the
  same 1,635D order as DiT-MPC.
- Added `exp:g1-29dof-wbt-v13-mlp`, a direct 29D action actor with hidden
  widths `[2240,2240]`; its 8,749,469 mean-network parameters are within 0.43%
  of the 8,712,045-parameter deployed V13 diffusion actor.
- Added independent frozen-teacher hidden-width configuration so the larger
  matched student can load the original `[512,256,128]` teacher checkpoint.
- Added a real-artifact cross-repository parity command covering all condition
  samples, history timing, coordinate transforms and H0 action labels.

### Design Rationale
- The MLP baseline must differ in learning architecture rather than privileged
  information or parameter scale.  It therefore receives the exact same
  deployable goal/proprio/object tensors but predicts only the current action,
  without H32 state supervision or candidate search.
- Dimension queries are forbidden from advancing stateful history, and reset
  padding repeats the first measured frame, matching the diffusion cache and
  online condition lifecycle.

### Notes & Caveats
- This branch implements and validates the matched observation/actor baseline;
  it does not launch an MLP run as part of the current Diffusion A/B experiment.
- The teacher checkpoint remains an external artifact and must be supplied in
  the training command.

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

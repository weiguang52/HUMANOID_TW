# Issue #23: light head + pelvis battery, zero-PPO load test

Updated 2026-12-08T22:09:41.331431+08:00. Branch: tw/assembly-261110-rl.

**Asset verification passed. Single-leg load/posture validation FAILED. No new-model PPO has been launched. Await maintainer review before changing caps, adding balance feedback, or training axis_decomposed_v5.**

Request: https://github.com/weiguang52/HUMANOID_TW/issues/23#issuecomment-7518992371

## Changes and invariants

- Derived asset: assets/assembly_261110_mass_v2/robot.urdf and usd/robot.usd.
- Head 0.300 kg, inertia scaled by actual original head mass ratio; head COM and all geometry unchanged.
- Battery 0.300 kg, uniform box 0.068 x 0.056 x 0.038 m, center base-local (0,0,-0.025) m. Its mass, COM and inertia are merged into base_link with the parallel-axis theorem. No new collision geometry or link is introduced.
- All original joints/limits, source meshes and collision geometry remain unchanged. Mesh paths refer to the existing accepted assets. No historical Stage0 evidence is overwritten.
- Existing robot contract/default training task still points to the historical mass model. This change provides an independently tested asset, not an automatic task/policy promotion.
- Original AssemblyServo / TBC ServoBank remains leg 0.6 Nm, upper 0.3 Nm, no-load speed 6.5 rad/s, command delay 10 ms. Motor-internal joint feedback remains unchanged; this open-loop reference test has no high-level observation-driven controller, so it does not exercise the task's 5 ms observation delay.
- Fixed 1 ms physics, armature 2e-4, Coulomb 0.01, viscous 0.002, ground friction 1, no robot self-collision, same nominal geometric initial state in both engines.

## Asset and COM verification

- URDF mass 1.094206302032 kg; head fraction 27.4171%.
- Zero-pose COM in base coordinates [-1.98171436313677e-19, -0.00041318703646258417, 0.0034657063634684713] m.
- URDF inertial mirror maximum 2.776e-17; authored USD mirror maximum 7.989e-10, below 1e-6.
- 31 rigid links: USD mass/COM/inertia reconstructed from authored principal axes and compared with new URDF, all passed.
- 100 full-30DoF random poses: new Pinocchio vs MuJoCo max 1.99e-16 m / 9.54e-16 rad; new Pinocchio vs accepted original geometry exactly unchanged.
- Actual Isaac vs new Pinocchio maximum 3.892818e-07 m / 4.816765e-06 rad; passed 1e-5 m / 1e-4 rad.
- Actual PhysX mass/COM, not only a URDF estimate: isaac_runtime_mass_com.json. Bent-standing whole-body COM z about 0.278758 m; actual Isaac vs CPU COM difference 9.229e-08 m. This bent-knee pose is different from the request's zero-pose ground COM example; do not compare their heights as if the root pose were the same.

## Two-second bent-knee hold

Steady below means mean absolute torque over the final 1 second; peak covers the complete 2 seconds. All percentages use the unchanged 0.6 Nm leg stall cap.

|Joint|MuJoCo steady / peak %|Isaac steady / peak %|
|---|---:|---:|
|left_hip_pitch_joint|1.62 / 3.29|1.03 / 4.75|
|left_hip_roll_joint|4.90 / 5.65|2.36 / 2.39|
|left_hip_yaw_joint|0.98 / 1.81|0.10 / 0.53|
|left_knee_pitch_joint|30.31 / 39.75|29.64 / 36.54|
|left_ankle_yaw_joint|1.84 / 2.36|3.03 / 3.19|
|left_ankle_pitch_joint|23.51 / 28.94|22.25 / 23.87|
|right_hip_pitch_joint|1.37 / 3.47|1.65 / 4.68|
|right_hip_roll_joint|0.75 / 1.53|0.35 / 0.49|
|right_hip_yaw_joint|1.80 / 2.40|2.16 / 2.49|
|right_knee_pitch_joint|23.78 / 39.79|27.90 / 36.78|
|right_ankle_yaw_joint|0.63 / 2.34|1.76 / 1.79|
|right_ankle_pitch_joint|18.17 / 28.92|21.19 / 24.09|
|Lfoot_joint|2.26 / 3.25|0.65 / 6.41|
|Rfoot_joint|1.70 / 2.98|4.58 / 7.26|

mujoco: root height change -2.681 mm; retained 99.021%; tail target-angle RMS error 0.00631 rad.

isaac: root height change -1.392 mm; retained 99.492%; tail target-angle RMS error 0.00662 rad.

## 15 mm single-leg/support-transfer diagnostic: failed

Offline IK produces two feasible geometric keyframes: COM projection at the support-foot body origin with both feet down, then the opposite foot raised 15 mm. Foot-position residuals are below 2e-8 m. Dynamic runs start ONLY in the common nominal pose with a free base: 1 s hold, 2 s smooth weight shift, 1 s smooth lift, 2 s hold. Only joint position commands are supplied; IK root/COM is never imposed.

This is a diagnostic trajectory under the original motor law, **not a validated balance controller and not a proof that a commanded lift was dynamically achieved**. It fails in both engines. A low foot can appear elevated after the torso has fallen; such data must not be called successful single support.

|Engine|Support|First diagnostic loss of posture (s)|Leg peak before loss (Nm)|First near-stall time (s)|
|---|---|---:|---:|---:|
|mujoco|left|2.510|0.532026|None|
|mujoco|right|2.575|0.523871|None|
|isaac|left|3.637|0.579754|3.848|
|isaac|right|3.613|0.585309|3.827|

Diagnostic loss timing uses root tilt >30 degrees or root height <80% nominal solely to establish chronology; this is not a replacement formal gate. Near stall means >=99% of 0.6 Nm.

MuJoCo does not reach the stall cap. Isaac reaches it only after the recorded loss of balance. Therefore these tests do **not** establish that the initial failure is caused by the 0.6 Nm cap. There is no successfully retained single-support case from which a minimum non-saturating torque can be measured. No increased cap is promoted, no guessed minimum is reported, and no blind torque sweep is used to mask the failed reference/control behavior.

The next decision is whether to authorize a separately specified feedback support-transfer diagnostic (with the same cap) or another explicit load-test protocol. Asset correctness and static standing alone do not authorize PPO.

## Formal Gate 1 and pending work

gate1_frozen_protocol.json transcribes the maintainer's new thresholds: 9 commands x16 random phase resets per seed, 20 s deterministic first episode without reset concatenation, 5 training seeds for Gate1A, and zero-shot MuJoCo Gate1B plus colored front/side videos. It is a frozen specification, **not a claim that the old eight-phase diagnostic evaluator already implements it**. Five seed identities/random-phase schedule and actual evaluation implementation remain pending.

After explicit maintainer confirmation and a qualified load result, prepare axis_decomposed_v5: lateral_v4 with only XY tracking changed to 0.5 exp(-(ex/.08)^2)+0.5 exp(-(ey/.04)^2), weight 3.0, seed42,2500 updates. No new-model checkpoint exists yet.

## Reproduction on the remote data disk

Run from /root/gpufree-data/projects/HUMANOID_TW. CPU wrapper uses the existing remote env_supermimic and stage0_dependencies; Isaac wrapper uses the installed remote Isaac Lab.

1. python scripts/assembly_261110_mass_v2/build_mass_asset.py
2. bash scripts/assembly_261110/python_isaac.sh /root/gpufree-data/projects/IsaacLab/scripts/tools/convert_urdf.py assets/assembly_261110_mass_v2/robot.urdf assets/assembly_261110_mass_v2/usd/robot.usd --joint-target-type none --headless
3. bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_mass_v2/audit_cpu_fk_com.py
4. With PYTHONPATH=scripts/assembly_261110, run audit_usd_inertia.py and audit_isaac_fk.py under the Isaac wrapper.
5. CPU wrapper: standing_mujoco.py, build_lift_reference.py, lift_mujoco.py.
6. With PYTHONPATH=scripts/assembly_261110, Isaac wrapper: standing_isaac.py, lift_isaac.py.
7. CPU wrapper: summarize_load.py.

standing_initial_state.json preserves the common accepted nominal pose; its source-model hash refers to the original geometric contract. New asset hashes are in asset_build.json.

robot.xml is the serialized MuJoCo mass-model specification. Runtime damping/friction/contact-mask settings are applied by the scripts and must also be applied on reload; the XML alone is not a complete runtime recipe.

The NPZ files contain actual physics-tick root/joint/torque/contact traces. No videos are claimed or attached for these load tests. No mounted data was copied to the local computer.

LFS delivery: all five USD objects uploaded successfully and a second server batch reports them present. Full remote-download hash verification timed out and is not claimed; see usd_lfs_receipt.json.

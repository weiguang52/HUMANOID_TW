# Diagnostic MuJoCo Sim-to-Sim probe — v11 seed42

2026-12-12 08:26:15.368352 Asia/Shanghai

Requested by issue #23 comment 7639694616. This is diagnostic_s2s_probe, not formal Gate1B acceptance. Gate1A remains failed. No policy promotion and no new five-seed training.

## Result

5/9 commands survived the full 20s. Four first-episode tilt terminations (44.44% of this nine-command diagnostic sample). A single fixed phase 0.125, one trial per command; this is not a population fall-rate estimate. No failed sample was replaced or rerun.

|Command|Duration s|Mean vx|Mean vy|Mean wz|vx MAE|vy MAE|wz MAE|Heading deg|Leg stall samples %|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|stand|1.716|-0.07422|-0.10183|0.24829|0.07426|0.10618|0.36670|14.64|1.09890|
|forward005|1.434|-0.14243|-0.04659|0.35408|0.19243|0.05217|0.54382|29.60|1.43455|
|forward010|20.000|0.11155|0.00125|0.00053|0.01435|0.00813|0.07048|1.18|0.09250|
|forward015|20.000|0.16083|0.00344|0.00089|0.01565|0.00886|0.08221|1.67|0.10929|
|forward020|20.000|0.19833|0.00446|0.00081|0.01431|0.00919|0.09413|1.44|0.11321|
|left005|2.186|-0.01648|-0.08309|-0.07076|0.01893|0.13340|0.12423|-16.39|1.54882|
|right005|20.000|0.00123|-0.04002|-0.00107|0.01541|0.01121|0.05367|-1.23|0.02321|
|turn_left03|1.366|-0.12970|-0.09503|0.56966|0.13075|0.10044|0.41981|39.60|1.29680|
|turn_right03|20.000|-0.00591|0.00256|-0.20397|0.00916|0.00565|0.10396|-233.69|0.00893|

Early failure: stand 1.716s, forward005 1.434s, left005 2.186s, turn_left03 1.366s; first reason tilt (>0.8 rad). Their errors, heading and clipping are partial-duration diagnostics, never comparable to successful 20s gate metrics. Forward010/015/020, right005 and turn_right03 complete 20s. Right turn survives but undertracks yaw; survival does not imply command acceptance.

## Alignment and invariants

Actual Isaac runtime: eight control steps, including two zero actions and alternating out-of-range actions. NumPy deployment recomputes all 101 observation elements and bounded actions from these records. Errors: observation 1.192e-7, actions 5.067e-9; 5ms sensor and 10ms command delay sequences exactly equal the actual torch PhysicsDelay implementation; ServoBank torque error <6e-17. Canonical control frame is native +Y forward / -X left. Policy dt20ms, physics dt1ms, gait period0.4s, action rate3rad/s (0.06rad per control step), action clamp[-1,1]. Applied-action observation uses the delayed position target, not the latest raw action. Gyro is explicitly transformed from world to base frame; MuJoCo local inertial-principal-axis output is not used. World-Z angular velocity is used for reported yaw metrics to match Isaac evaluation.

The zero policy one-control-step test keeps the default command unchanged for 20 physics ticks. Zero-input final root state differs between engines by max0.000504 in mixed position/quaternion components; the control contract matches, while contact integration is not expected to be bit-identical. This does not prove all dynamic differences absent. See alignment_verification.json and actual isaac_alignment_trace.json.

The independent HUMANOID_TW robot.xml derives from the already accepted mass_v2/S74x33 model. Joint ranges are aligned to actual Isaac asset values; five substantive old-limit differences are listed in model_derivation.json (hip pitch both sides, neck yaw/roll/pitch). All mass, COM, inertias, joint axes, geometry, collision masks/friction, armature/damping/frictionloss arrays remain exactly equal to the accepted MuJoCo model. No TBC source or asset edits. Original TBC tracked status and source hashes verified unchanged. Mass1.094206302kg. ServoBank unchanged, leg0.6/upper0.3Nm,6.5rad/s,10ms command/5ms sensor; no sensor noise, matching Isaac PlayCfg diagnostic conditions.

Exported policy parameters compared bitwise to the fixed seed42 final checkpoint actor; SHA256 and model hash in raw_validation.json. No warmstart, tuning, altered policy, or checkpoint selection.

## Evidence and videos

result.json + nine per-command JSON files: complete command results and all30 joint peak torques, peak/cap percentages and clipping samples. raw_validation.json independently recomputes every delivered mean/MAE/torque/clip metric from 1kHz trajectory records. Clipping means |actual torque| >=99.9% stall cap, with physics ticks x14 leg joints as denominator. Raw first-failure samples are included. No reset concatenation.

18 H.264 videos, front+side for every command. video_encoding_audit.json validates codec and exact frame counts. Native MuJoCo precolored robot_colored.xml preserves every physical model array; visual mesh group1 shown, collision boxes group2 hidden. Legend: blue left, orange right, green trunk, yellow head. Cameras follow translation with fixed world azimuth; during turns the front-labelled camera is not continuously frontal. Raw qpos replay only; no smoothing, controller rerun or postfailure hold. 30fps output; fractional failure durations round up to next video frame. Contact sheets cover first/middle/final frame for all18 videos and were visually inspected: color, mesh details, full body framing, attached parts and turning/failure consistency.

Server video index: /root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/diagnostic_s2s_probe/videos/index.html

[Live preview through this chat SSH tunnel](http://127.0.0.1:18769/datasets/practice9/assembly261110_stage1_issue23/diagnostic_s2s_probe/videos/index.html). Available while server and tunnel remain active. Raw data and videos remain on the server, not copied to the local computer. No HumanML3D source: this experiment uses velocity commands, not motion-reference replay.

## Interpretation and stopping point

This probe reveals a substantial engine-transfer gap despite a verified control-coordinate and delay adapter: low-speed/stand/left tasks fail while faster forward commands succeed. Current evidence does not isolate contact solver, damping, friction, phase sensitivity or training distribution as the cause, nor prove a single parameter fix. Short clips must not be presented as 20s achievements. Preserve this exact failing baseline for the next proposal.

Per maintainer instruction, report now and stop. Await a combined next training design addressing symmetry, broad forward reward basin, and any evidence-based sim-to-sim randomization; do not launch another five-seed round.

## Reproduce

```bash
bash scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/export_s2s_alignment.py --headless
bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage1/verify_s2s_alignment.py
bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage1/diagnostic_s2s_probe.py
bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage1/audit_s2s_probe.py
bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage1/render_s2s_probe.py
```

The evidence JSON preserves the original actual alignment trace. Regeneration is an explicit diagnostic rerun, not a replacement for archived results.

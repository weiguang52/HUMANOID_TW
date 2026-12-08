# Issue23 approved mass_v2 axis_decomposed_v5

Authorization: https://github.com/weiguang52/HUMANOID_TW/issues/23#issuecomment-7521259390

Assembly Stage1 task now defaults to the accepted1.094206kg mass_v2 USD. No changes to TBC, legacy urdf0711 task or Stage0 evidence. Geometric robot_contract nominal/sole data is deliberately reused because the accepted mass variant preserves all joints and collision geometry.

V5 extends lateral_v4 and only replaces its XY reward function with0.5 exp(-(ex/.08)^2)+0.5 exp(-(ey/.04)^2), weight3 unchanged. Fresh seed42 training,4096envs,2500updates. No old policy loaded for training. The same noise/mass/material randomization, servo dynamics, action bounds, other rewards and PPO settings are retained. This experiment also changes mass and budget versus historical1000-update baselines; do not attribute all behavior changes solely to reward arithmetic.

Zero-PPO preflight:16envs,110policy steps, actual new mass range1.07005-1.12412kg under existing startup randomization. Formula, sole joints, action/observation dimensions, .6/.3 torque caps,10/5ms delays and finite values passed. Initial5-step smoke did not reach the every24-step timing logger and failed on the missing log; retained honestly as initial_short_smoke_failed.json. Corrected110-step run passes.

Evaluator interface smoke:0.5s,9commands,1phase, old lateral checkpoint ONLY as an interface probe on the new mass model, not a policy acceptance test or warm start. Observed exactly500physics torque ticks per environment. The evaluation observer records actual torque peaks/clipping at1kHz on the first episode; it does not change actuator outputs or concatenate resets.

Launch: bash scripts/assembly_261110_stage1/run_axis_decomposed_v5.sh in tmux assembly23_axis_v5. State directory /root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/axis_decomposed_v5_seed42_v1. Full result/log/checkpoints stay on the remote data disk.

The worker checks2500completed updates and checkpoint integrity, then automatically runs9commands x8evenly-spaced phases x20s deterministic first episodes, matching historical diagnostic phase protocol, followed by two complete comparisons against lateral_v4 and clearance_v3. These72trials are preliminary single-seed diagnostics, NOT the frozen5seed x9x16random-phase formalGate1. Failures keep partial duration and original fall reasons.

The worker stops at diagnostics_complete_pending_review; no automatic policy promotion, no5seed run or MuJoCo Gate1B. A later review must report forward.20, both sides.05, both yaw directions, falls, heading and actual motor saturation before deciding whether v5 is promising. Per-case motor torque data is available in the evaluator result; historical policy-step torque snapshots must not be represented as1kHz saturation evidence.

At prelaunch this report does not claim a trained policy or completed evaluation. Baseline measured runtime is~6942s/1000updates, so2500updates are approximately4.8hours plus setup/evaluation; actualETA depends on sustained throughput. Keep the server running; checkpoints are saved every100updates.

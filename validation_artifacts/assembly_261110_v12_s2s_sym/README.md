# v12_s2s_sym — authorized single-seed dual-engine experiment

Issue #23 authorization: https://github.com/weiguang52/HUMANOID_TW/issues/23#issuecomment-7640087476

Status: training startup; no v12 locomotion result yet. This is not formal five-seed Gate1A/1B acceptance.

Based on yaw_weight_v11, retaining mass_v2, nominal 0.6 leg/0.3 upper Nm, 10ms command/5ms sensing, heading fraction0.65, yaw std0.15/weight2.15. One fresh seed42,4096envs,2500updates. The short four-update smoke is a separate run and is never loaded as a warmstart.

Changes:
- RSL-RL5.0.1 symmetry_cfg: augmentation and mirror loss enabled, coefficient0.1. Stage0 mirror joint permutation/signs, canonical axial gyro(-,+,-), polar gravity(+,-,+), commands(+,-,-), critic velocity(+,-,+), phase(sin,cos)->(-sin,-cos).
- Forward reward: .5*(.75*exp(-(ex/.08)^2)+.25*exp(-(ex/.25)^2))+.5*exp(-(ey/.04)^2), totalweight3.
- Training reset offsets +/-0.03rad and velocities+/-0.1rad/s; pushes every3-6s, XY+/-0.08m/s, roll/pitch+/-0.15rad/s; staticfriction0.55-1.15,dynamic0.45-1.05; internal servo Kp sampled independently perenv/joint0.9-1.1 at startup. Stalltorques and no-loadspeed remain0.6/0.3Nm and6.5rad/s. Randomization changes only training; PlayCfg physics/events identical to v11 (only unused linear reward function differs).

Mirror detail: original nominal standing pose is not exactly symmetric (max offset0.02250754rad). Therefore relative joint observations and normalized target actions need affine offsets: mirror absolute q with accepted Stage0 signs, then subtract the unchanged nominal angle. A signs-only transform would violate the physical contract. Both applied-action and action mirrors use the same conversion. The preserved small geometric asymmetries and non-invariant clipped action box remain disclosed; no geometry/default posture change is hidden in augmentation.

Preflight evidence: mirror_unit_test.json covers2048samples,policy101/critic104/actions30, double-mirror error<4.8e-7 and physical absolute-target error<1.2e-7. Four-update/256env smoke completed finite; mean symmetry losses0.0195,0.0207,0.0225,0.0242 show the actual RSL-RL path ran. Gain range0.9-1.1, nominalstallcaps verified, PlayCfg isolationassertion passed. Full smoke config/agent snapshots retained.

The tmux queue assembly23_v12 runs scripts/assembly_261110_stage1/run_v12_dual_engine.py. Data root: /root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23. Training v12_s2s_sym_seed42_v1; Isaac evaluation v12_s2s_sym_isaac_seed42; MuJoCo v12_s2s_sym_mujoco_probe. Status v12_queue_status; supervisor v12_supervisor.log; training v12_training.log.

After training: audit final checkpoint, run deterministic Isaac9x16random phasesx20s(seed100042), then unchanged MuJoCo nine-command diagnostic at fixedphase0.125 with18front/side videos and encoding/framecounts. Retain every failed sample and first-failure cause. Sourcehashes fixed at queue launch; failed work preserved for explicit recovery. Stop at dual_engine_complete_pending_visual_review_and_report. Final manual visual review and issue/Notion report remain required. No automatic five-seed training or policy promotion.

Reproduce preflight:
```bash
bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage1/test_v12_symmetry.py
```
The single-seed queue must only be started once; existing interrupted training is refused, never silently overwritten.

First-reset buffer fix: the first full startup was stopped at observed iteration3 when measured initial qvel was zero despite configured offsets. Isaac soft_joint_vel_limits is zero until the first actuator update. A training-only startup event now initializes this derived buffer from existing actuator limits before reset_joints_by_offset. No physical limit changes. The corrected four-update smoke measured initial qvel range [-0.09995588660240173, 0.09997940808534622]. Invalid startup output/logs preserved as v12_startup_velocity_buffer_attempt1, never reused. The main seed42 run restarts fresh after this preflight.

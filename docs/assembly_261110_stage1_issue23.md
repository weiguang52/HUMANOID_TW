# Issue23 Step1A: Assembly261110 opt-in PPO bring-up

Stage0 was formally accepted and issue22 closed in
[maintainer comment7499740944](https://github.com/weiguang52/HUMANOID_TW/issues/22#issuecomment-7499740944).
The accepted Stage0 directory and assets remain unchanged from c2df607d.
This work stays on tw/assembly-261110-rl. It does not change the old TW task.

## Implementation and robot-specific choices

Task ID: Unitree-TW-Assembly261110-Velocity.
Use scripts/assembly_261110_stage1/train.py, not the old locomotion trainer with
legacy experiment-profile mutation.

| Item | Configuration |
| --- | --- |
| Asset | Accepted30DoF Assembly261110 USD, S74x33 sole, symmetric0.903286677kg nominal mass |
| Motor | Inherits accepted AssemblyServo law:0.6Nm legs/ankle roll,0.3Nm upper body;6.5rad/s;4deg full duty; armature2e-4; joint Coulomb/viscous0.01/0.002 |
| Timing | Physics1ms, policy20ms (50Hz), command delay10ms, proprioceptive/orientation sensing5ms captured on every physics step |
| Observation | Actor101: gyro,gravity,commands,30 q offsets,30 qd,30 actually applied normalized targets,phase. Critic104 adds true linear velocity. Commands/last applied target/phase are controller quantities; critic is privileged. |
| Frame | Native body+Y is forward, -X is left. Nominal world yaw already about-90deg. World rotation alone does not change body-axis semantics: gyro/gravity use the canonical forward-left basis, horizontal velocities/rewards and heading use native+Y projected into world. |
| Heading |80% heading-controlled environments, stiffness1, target offset within+/-0.5rad from current heading; other environments track yaw-rate.30% standing commands. Ideal root orientation is delayed5ms; gyro bias is applied to gyro observations, not integrated into an estimator. |
| Commands |vx[-0.10,0.25]m/s, vy+/-0.08m/s, yaw-rate+/-0.5rad/s, resample8-10s |
| Targets |Absolute offsets from accepted nominal standing pose; requested actions clipped+/-1, targets clipped to joint limits, target slew<=3rad/s (<=0.06rad per policy step) |
| Action scales |Hip pitch0.20rad,knee0.25,ankle pitch0.15,other leg/ankle roll0.10,arms0.08,waist/neck0.05 |
| Gait |0.4s, alternating phase,55% nominal stance,2cm sinusoidal sole clearance; phase randomized at reset |
| Feet |left_foot_terminal/right_foot_terminal for all foot rewards and contact extraction. Intermediate left_foot/right_foot are not allowed ground-contact substitutes. |
| Randomization |Base/head mass scales0.95-1.05 with inertia recomputation; static friction0.7-1.1,dynamic0.6-1.0 (dynamic<=static); gyro bias+/-0.01rad/s; raw gyro/gravity noise+/-0.01, q+/-0.003rad, qd+/-0.05rad/s; root XY velocity push+/-0.04m/s every8-12s |
| PPO |Fresh seed42,24 rollout steps/update,10 updates for smoke; MLP256/256/128,initial std0.2, initial lr3e-4/adaptive, entropy0.002,5 epochs,4 minibatches,gamma0.99,lambda0.95 |

Rewards: linear tracking3 (std0.08m/s), yaw tracking2 (std0.4rad/s), alive0.5;
vertical velocity-2, roll/pitch velocity-0.5, tilt-2, height-10 at0.272633m;
joint acceleration-2.5e-7, action rate-0.02, limits-5, normalized effort-0.05;
upper-body deviation-0.2, gait0.5, clearance0.5, stance foot orientation-0.5,
slip-0.1, nonfoot contacts-1.
Termination:20s timeout, root height<0.14m, tilt>0.8rad, torso/head ground contact>0.5N.
Self-collision remains disabled as in the accepted paired-physics baseline.
This is a velocity-command task from scratch; no HumanML3D motion dataset or old policy is loaded.

## Actual verification

1.16-env zero-action bring-up,48 control steps: finite observations/actions/rewards,
  30 actions,101/104 observations, exact terminal-foot bindings;10/5ms delay
   measured. Last mean foot Fz4.584/4.296N. No PPO updates in this check.
2.4096-env seed42 smoke:10 PPO updates completed,983040 RL transitions,
  19660800 physics-env transitions; scene setup22.962s, training segment70.152s,
  about14013 RL transitions/s. All10 audit samples finite; measured delays10/5ms,
  max normalized torque1.0 (max0.600000024Nm is float32 representation).
  Actual randomized total mass0.879318-0.927250kg.
3. Saved final checkpoint iter9 exists and every floating tensor is finite.
  SHA256 and server path are in smoke4096_summary.json. All35 TensorBoard scalar
  tags are finite; full10-update scalar records and logs are retained.
4. Separate16-env randomization audit actually triggers the8-12s interval event
  using a12s scheduler increment, then advances24 zero-action control steps.
  It checks the real mass/material ranges, nonzero gyro bias and bounded
  velocity change. This is a term-binding test, not20s robustness validation.
5. Git diff and payload hashes confirm the accepted Stage0 data/asset are unchanged.
  Tested with installed RSL-RL5.0.1; its compatibility helper resolves actor=policy
  and critic=critic groups. It currently emits a non-fatal warning about automatic
  group inference; these observation dimensions and resolved semantics are recorded.

## Performance is not accepted yet

Ten updates establish the pipeline, not a converged policy. Last training logger
mean episode length is122.48 steps (about2.45s); tilt termination remains dominant.
The episode buffer is initially randomized, and training metrics are not the
fixed-reset20s evaluation protocol. No Gate1A fall-rate, heading-drift or tracking
acceptance is claimed. No five-seed training, ONNX/TorchScript deployment or
MuJoCo zero-shot acceptance has been performed.

Per issue23, submit this preflight report first (the issue explicitly permits
direct preflight confirmation), then confirm the single-seed feasibility/full
five-seed phase. Future Gate1 evaluation must hold commands/heading targets fixed,
count first failures without hiding resets, use20s trials and retain raw metrics.
Velocity-error numerical tolerances and trial counts should be fixed before
formal acceptance. Command-only evaluation has no HumanML3D source clip.
Future video delivery must use a separately precolored exact asset with front/
side views, legend, correct camera labels and verified encoding/frame counts.

## Reproduce on the data disk

Use a fresh output directory:
```bash
scripts/assembly_261110_stage1/python.sh scripts/assembly_261110_stage1/train.py \
  --headless --num-envs 4096 --updates 10 --seed 42 \
  --out /root/gpufree-data/datasets/practice9/assembly261110_stage1_issue23/new_smoke
```
CLI flags require spaces: --num-envs 4096, --updates 10, --seed 42.
The recorded tmux worker is scripts/assembly_261110_stage1/run_preflight.sh;
it refuses an existing output directory. Its worker_status.json checks the actual
result manifest because Isaac may exit0 even after a Python exception.
Run audit_preflight.py to independently check saved weights/curves/frozen inputs.
No large files are written to the system disk or copied to the local computer.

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

## Single-seed feasibility continuation (2026-12-08)

The user explicitly authorized a long-term goal and continuation. The first
feasibility run uses the unchanged preflight task/agent configuration: 4096
environments, seed 42, 1000 fresh PPO updates, save interval 100. It is launched
with `run_feasibility.sh` in tmux `assembly23_seed42`. This is Step 1A exploration,
not the five-seed formal study. Outputs stay on the data disk under
`assembly261110_stage1_issue23/feasibility_seed42_v1`.

`evaluate.py` defines `first_episode_v1`: fixed stand; forward 0.05, 0.10,
0.15, 0.20 m/s; left/right 0.05 m/s; left/right turn 0.3 rad/s. It uses the nominal
model without observation corruption, mass/friction randomization, or pushes;
the actual actuator and 10/5 ms delays remain enabled. Straight and lateral
commands retain heading feedback; turns retain the specified yaw rate.
Eight deterministic starting gait phases per command are diagnostics, not
independent seeds or a statistical demonstration of <1% fall probability.

Every first termination is recorded, including the pre-reset physical state.
Only the original episode contributes to each metric; subsequent automatic
resets never repair a failed trial. Terminated trajectories are labelled with
their actual duration and must not be compared as full 20-second successes.
All cases save raw root/joint/body pose, actions, contacts and torques for later
review/rendering. Heading errors for turns are relative to integrated commanded
yaw, while straight commands target the initial heading. Speed MAE includes
startup and all valid samples; no transient is discarded. No speed acceptance
threshold is invented here. Formal statistical trial counts and speed thresholds
must be fixed before Gate 1A, which remains unclaimed.

The inference policy is deterministic (RSL-RL 5.0.1 MLPModel default
`stochastic_output=False`). The evaluated checkpoint is hashed and exported to
TorchScript. `queue_feasibility_evaluation.sh` waits for a successful **final**
1000-update checkpoint, evaluates it without checkpoint selection, and leaves
status `diagnostics_complete_pending_review`. It does not launch further seeds,
declare acceptance, or modify TBC.

## Feasibility failure and controlled support-load experiment

The seed42 1000-update final policy survived all72 nominal20s diagnostic trials
but did not track commands: vx0.20 produced about0.001116m/s, and turn yaw MAE
was about0.297rad/s for0.3rad/s commands. This fails locomotion feasibility.
Both terminal feet remained loaded throughout straight-command trajectories.
Existing gait_contact rewards partial phase matches even in permanent double
support; clearance does not require unloading. These are plausible local-optimum
factors, not a proof of the sole cause.

Hard-limit-constrained FK found14.3/14.7mm flat-ish sole clearance within the
existing action box; these are feasible samples, not certified maxima. Open-loop
ServoBank lift ramps failed tilt at1.715/1.881s and barely cleared the floor.
Nominal CoM projection lies outside either single-foot sole by6.6/10.4mm. Static
geometry does not impose a static-stability requirement on dynamic walking.

Explicit --variant support_load_v2 replaces ONLY the gait reward term with
continuous measured vertical load-fraction matching to the existing0.4s phase
and changes its weight0.5 to2. It multiplies by total load/body weight, capped1,
so flight cannot score as good support. All other rewards, scales, commands and
physics are unchanged; baseline remains default. Numerical checks score correct
single support1, equal double support0.135335, wrong single support0.000335,
flight0. A4096-env10-update smoke is required before the same1000-update seed42
comparison. No5-seed expansion or formal acceptance is authorized by survival
alone. See issue23 failure report7504001354 and the saved diagnostic JSONs.

## Final-checkpoint comparison

compare_trials.py reconstructs the exact sole-corner heights from saved link
poses and reports first-episode command tracking, unloading fractions and height
above5mm alongside survival. It excludes all post-failure resets, labels partial
durations, and does not invent formal acceptance thresholds. A baseline self-
comparison was executed for all9 cases and matched exactly. The forward0.20
baseline had zero unloading and zero samples above5mm.

queue_support_report.sh waits for the support_load_v2 final evaluation, then
writes support_load_v2_comparison.json and renders its forward020 saved states.
It exits on training/evaluation failure and never selects intermediate weights.
The comparison script loads each compressed trajectory array once.

## support_load_v2 final result and clearance_v3 preflight

The1000-update seed42 support-load run completed. All72 nominal20s diagnostic
trials survived. Forward commands0.05/0.10/0.15/0.20m/s achieved means
0.0460/0.1031/0.1561/0.1891m/s, with MAE0.00584/0.00870/0.01709/0.01867m/s.
Worst straight heading error was4.63deg. This improves on stationary baseline
but is NOT full Stage1 acceptance: lateral speeds remained near zero, turn
MAE was0.1753/0.0680rad/s for left/right0.3rad/s targets, and sole height never
exceeded5mm (maximum across cases about3.16mm). Standing drifts forward
about0.0059m/s. Reported in issue comment7507094302.

The follow-up opt-in --variant clearance_v3 changes only clearance function and
weight0.5->2 over support_load_v2. Its score requires positive sole clearance
and measured unloading, retaining original20mm target and all action/physics
settings. Numerical check: ground0,2mm0.02369,20mm1,loaded20mm0. A4096-env
10-update smoke must pass before a matched-budget run. No formal threshold
is relaxed and no5-seed expansion is implied.

Forward video is20s/600frames. Cameras retain world+X/+Y orientation while
translating with root XY, so a robot moving about4m stays visible. Original
link poses and visual meshes are unchanged. Frames0/300/599 were inspected;
full manual clip playback is not claimed. Exact metrics and encoding hashes
are in the Stage1 validation directory.

The clearance_v3 4096-environment10-update smoke completed in70.03s with finite
state/actions/rewards/observations and measured10/5ms delays and normalized torque
at most1. Matched1000-update seed42 training was launched2026-12-08 13:33 CST;
results are pending, not accepted. Independent saved checkpoint audit of the
support_load_v2 final model checked763208 floating elements, all finite, iter999;
SHA256f2a672851eb74fef1a2093bcb6b124901e7129e304fd968201ec5c2885ae76ea
exactly matches the checkpoint hashed by its deterministic evaluation. This
checks file integrity only and is not a locomotion acceptance test.

### Loaded-foot motion check

Low sole clearance alone does not prove sliding. A diagnostic of sole-center
finite-difference velocity, restricted to adjacent20ms samples with footFz>1N,
found mean0.000513m/s and95th percentile0.00249m/s for support_load_v2 forward020
(8871loaded samples). Only0.000225of loaded samples exceeded0.05m/s. This does
not support describing the0.189m/s base motion as mainly loaded-foot sliding.
The proxy includes rocking and is not an exact contact-point slip measurement.
The evidence supports load transfer with low clearance;5mm is a diagnostic line,
not an added formal gate. clearance_v3 tests increased clearance margin without
changing the accepted model or retroactively changing formal acceptance.

## clearance_v3 result: not promoted

The final1000-update policy survived72/72 nominal20s diagnostic trials.
Forward0.20 reached0.19285m/s and9.28mm peak sole height, compared with
support_load_v2 at0.18911m/s and2.66mm. However lateral mean velocity during
straight walking rose from0.00091to0.02594m/s. Right-turn yaw MAE worsened
from0.06805to0.23805rad/s; left turn improved to0.08697. Side commands
remain nearly stationary. This is not an overall better or accepted policy.
Both variants are retained. Repeated side-command failure is an unresolved
issue, not hidden by clearance/forward progress. Next hypotheses must be
tested explicitly; no5seed or Sim-to-Sim acceptance is claimed.

## lateral_v4 single-term experiment

Recorded side commands are +/-0.05m/s and exported actors respond differently
to left/right commands at a constructed nominal phase0 observation; there is
no evidence here of a completely disconnected lateral command. This is not
a proof of all-state interface correctness or causal diagnosis.

Explicit --variant lateral_v4 keeps clearance_v3 settings and changes only
linear tracking lateral scale0.08to0.04m/s, preserving forward0.08 and weight3.
A0.026m/s lateral error scores0.6554instead of0.8998;0.05scores0.2096instead
of0.6766. Pure forward and zero-error scores are unchanged.4096env10updates
completed71.13s, finite state/action/reward/observation and10/5ms delays/caps
passed. This does not demonstrate improved side movement; a matched-budget
final-checkpoint evaluation is still required. Physics/actions remain unchanged.

### Additional diagnostic video evidence

clearance_v3 stand,left005,turn_right03 were rendered from the predetermined
first phase0 trial, not selected for best performance. Each is20s/600frames
H264-yuv420p. Middle frame300 was visually inspected for model/camera/labels;
full manual playback is not claimed. Preview labels disclose standing residual
motion, failed side tracking and insufficient right turning.

A mesh-face audit counted345766triangles in original visual sources, display
parts and imported MuJoCo meshes, matching each mesh. Counts support absence
of face loss, not by themselves complete vertex/transform equivalence.

## lateral_v4 result: side improvement, forward regression

All72 nominal20s trials survived. Side commands+/-0.05m/s achieved
+0.04483/-0.04109m/s (MAE0.00745/0.00943), but right side also moved forward
0.03128m/s. Forward0.20 achieved only0.06405m/s versus clearance_v3 0.19285;
forward0.10/0.15 achieved0.05145/0.05918. Standing drifted backward0.00989m/s.
Turn yaw MAE0.10651/0.11956rad/s and integrated target error31.0/171.8deg
remain insufficient. This variant is not an overall best or accepted policy.

The remaining issue is balancing simultaneous command capabilities. All
variants, raw trajectories and final checkpoints remain preserved; no5seed or
Sim-to-Sim acceptance is claimed. A proposed next axis-reward decomposition
is only a hypothesis, not an established cause or completed improvement.

## Review before further expansion

The proposed arithmetic mean of axis Gaussian rewards was checked offline on
fixed lateral_v4 states. For forward020, it raises mean score0.07127to0.48304
while decreasing mean absolute forward reward derivative2.568to1.419. This is
not PPO policy-gradient evidence or a training prediction, and does not justify
claiming axis decomposition as a demonstrated fix. No new full run was launched.

Diagnostic forward/left/right/standing clips are20s/600frames; frame300 of
each was actually inspected. They disclose capability tradeoffs and are not
full manual playback or formal acceptance evidence.

Formal linear/angular tracking tolerances and per-command trial counts are
not specified numerically in issue23. They must be fixed before formal tests,
not chosen after observing outcomes. User clarification was requested. Existing
fall<1% and straight heading<30deg requirements remain unchanged. Neither this
request nor the current reports mean a policy passed all capabilities.

## Training-curve evidence and review boundary

All35scalar tags across1000updates for each of support_load_v2,clearance_v3
and lateral_v4 were finite. Complete scalar exports are preserved as gzip with
original and compressed SHA256 receipts. lateral_v4 linear reward mean rose
from1.59396(previous100) to1.68602(last100), about5.8%; sufficient convergence
is not proven. Thus final-policy tradeoffs are demonstrated only at equal
1000-update budgets and one seed, not as an inevitable capability conflict.
Longer training is not guaranteed to fix this either. Different reward
definitions make total-reward ranking across variants invalid.

Following the user's instruction to stop repeated unresolved tuning and report
to the issue, no new full training is currently running. A stage review is
needed before further expansion; formal tracking tolerances/trial counts were
requested, and the issue requires confirmation before five-seed/Sim-to-Sim
work. The full Stage1 goal remains incomplete and no policy is promoted.

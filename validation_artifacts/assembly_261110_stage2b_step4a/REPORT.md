# Step 2B-4a | CPU diagnosis, 2026-12-27

Stage 2B baseline per #25: **2B-3** (1f0dc516), replacing 2B-1. No PPO, GPU, new policy or control changes. Single seed; observational evidence.

## 006437: forward loss of balance during support transfer

[50 Hz timeline](window.csv) covers every available pose in 4.80-6.10 s (63 Isaac, 54 MuJoCo). No padding beyond 6.04/5.86 s. Both terminate on tilt at 6.060/5.866 s; zero MuJoCo foot contacts.

- 4.80-5.20: negative yaw request (~-0.21 rad/s) with oscillatory actual yaw; forward command rises from 0.084 to 0.10 m/s. Around 5.2 left support transfers to right. Pitch then grows across subsequent steps. First pitch above 5 degrees in the window: Isaac 5.34, MJ 5.28; above 10: 5.72/5.56.
- At 5.34 MJ right Fz is 9.8 N (left 0), pitch 7.2 degrees. By 5.44 load has swapped to left (9.5 N), pitch 8.3, forward 0.26 vs 0.12 commanded. At 5.64 right supports again, pitch 14.2, forward 0.45 vs 0.14. Isaac shows the same slower positive feedback: at 5.70 right supports, pitch 9.7, forward 0.26 vs 0.11. Roll is secondary.
- Maximum braking (-1.70 m/s^2 at 5.82) follows onset. By 5.84 forward command reverses (-0.019) while MJ moves at 0.95. This can compound the fall but cannot explain onset. Upper reference speed peaks at 4.303 rad/s at 2.52, only 1.869 at 5.98 in this window. Upper stall 0%, leg stall 2.12/2.78% (Isaac/MJ). Evidence favors a pitch recovery deficit around load transfer while turning and accelerating, not a coincident peak arm swing or braking impulse. No causal isolation of inertia, phase or command coupling.

## Turn response

[All 16 rows](turns.csv). Sign-normalize body wz by commanded direction. Gain = sum(actual * sign(ref))/sum(abs(ref)). Residual = mean(abs(ref) - signed actual), rad/s. All: |ref| > 0.15. Core: same condition throughout +/- 0.20 s, a sustained-turn proxy, not a constant setpoint.

|Clip|Engine|Mean request|Signed actual|Gain|Core residual|Below 45 mm %|Leg stall %|
|---|---|---:|---:|---:|---:|---:|---:|
|002707|isaac|0.280|0.048|0.170|0.250|6.07|0.40|
|002707|mj|0.280|0.050|0.177|0.247|4.45|0.71|
|000879|isaac|0.259|-0.006|-0.024|0.293|0.72|0.54|
|000879|mj|0.259|-0.016|-0.060|0.302|0.72|0.78|
|001646|isaac|0.269|0.096|0.357|0.167|1.53|0.60|
|001646|mj|0.269|0.082|0.305|0.185|1.53|0.70|
|012196|isaac|0.302|0.087|0.287|0.221|0.00|0.54|
|012196|mj|0.302|0.079|0.260|0.227|0.00|0.67|

Both engines underturn, even reversing net direction on 000879. Minimum lateral separation 43.37 mm across turn masks, above the 34 mm virtual threshold; 012196 never enters the 45 mm buffer. Hip yaw stall 0%. This weakens a simple hard-limit explanation but does not exclude learned avoidance, traction or speed-dependent torque limits. Heading derivative gains agree within 0.01.

Frozen rewards.track_yaw = exp(-(error/0.4)^2), weight 4. At 0.25 rad/s error the score is 0.677 and absolute slope 2.11 per rad/s before weighting. Nonzero local slope does not identify the PPO gradient. Width alone is unproven. Recommend a paired yaw-only command sweep with fixed upper reference and matched initial phase before changing rewards; separately compare original vs smoothed deceleration and phase offsets on 006437. No interventions run.

## Reproduction

From repository root run bash scripts/assembly_261110_mass_v2/python_cpu.sh validation_artifacts/assembly_261110_stage2b_step4a/diagnose.py with baseline artifacts. CPU observer replay recovers MJ torques and checks every pose to 1e-7. Body x forward (+Y native), y left; roll/pitch in degrees after frame conversion. Heading-frame velocity and command derivatives by 20 ms finite differences, wz via relative rotation log, one-sided at edges. SI except degrees, mm and %. Fz from support.csv (sampled, not impulses). Stall = fraction at rated torque within 1e-6 Nm, 12 legs / 16 upper, excluding two foot joints. Reference upper_peak is max absolute joint velocity. Ground reaction samples and 50 Hz pose derivatives cannot resolve sub-frame impacts.

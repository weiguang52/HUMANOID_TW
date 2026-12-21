# Step 2A-4d | 001828 at 0.7x

Keep Step 2A-3b as the comparison baseline. The 36 mm threshold eliminated all reference penalties but both engines tilted earlier. No promotion. Paused for review.

[Config diff](config.diff) against f2977db1 changes only min_dist from 42 to 36 mm. Weight -50, root rotation 2, hashed derived trajectory, mass_v2, AssemblyServo, delays 10/5 ms, RSI and next-frame residual unchanged. Zero PPO probe passed (0/347 penalized vs 33/347, maximum and frame zero both 0), nominal and alignment passed. Seed 42 from scratch with 4096 environments. Only final weights evaluated from frame zero in deterministic Isaac Lab and zero-shot MuJoCo S74x33 + ServoBank. 000433 remains on hold.

| Updates | Mean episode length (steps) | Mean reward |
|---:|---:|---:|
|500|37.27|6.10|
|1000|47.70|7.27|
|1500|50.53|7.45|
|2000|58.26|8.40|
|2500|60.02|8.58|

Both measures still rose in the final 500 updates. Five log samples from one seed cannot establish convergence.

| Engine / mm | Valid s | Completion % (6.92 / 6.94 s) | Forward / matching reference mm | Lower14 / upper16 MAE rad | Leg / upper saturation % |
|---|---:|---:|---:|---:|---:|
| Isaac 42 |3.56|51.45 / 51.30|541 / 591|.07294 / .03651|1.926 / .246|
| Isaac 36 |1.44|20.81 / 20.75|75.33 / 221.30|.06713 / .04897|.298 / .087|
| MuJoCo 42 |3.00|43.35 / 43.23|649 / 500|.06409 / .03877|1.286 / .375|
| MuJoCo 36 |2.66|38.44 / 38.33|562.88 / 434.81|.06040 / .04558|.913 / 0|

347 samples span 346 intervals. Last valid 50 Hz samples precede tilt triggers at 1.460 and 2.669 s. MAE and torque cap fractions cover unequal windows. Isaac traveled backwards by 50.28 mm after 1 s while the reference advanced 65.37 mm.

| Signed mean yaw error (degrees, 50 Hz) | 0-1 s | 1-2 s | 2-3 s |
|---|---:|---:|---:|
| Isaac 42 |+15.38|+35.40|+36.91|
| Isaac 36 |+8.54|+15.92 through 1.44|unavailable|
| MuJoCo 42 |+4.90|+15.96|+10.86|
| MuJoCo 36 |-3.04|+5.39|+53.81 through 2.66|

MuJoCo foot-foot contact rose from 198/3013 ticks (6.57%, 6 runs) to 319/2669 (11.95%, 16 runs). First contact moved from 2.350 s to a single tick at 0.471 s. The longest new run spans 2.337-2.596 s inclusive. Minimum signed world / heading lateral gaps changed from 12.65 / 29.38 to 21.68 / 23.05 mm. Removing reference conflict alone did not prevent collisions.

[Baseline](../assembly_261110_stage2a_step3b/REPORT.md) | [Metrics](walk/final.json) | [Checks](walk/verified.json) | [Isaac 50 Hz Fz](walk/isaac_fz.csv) | [Audit](audit.json) | [Training](milestones.json)

Server videos (H.264, 800x600, 50 fps, 134 frames each), SHA256 and repository-relative paths

~~
d7546d7ada8191883e94a1b37535baaf4cce5e922903b4a09cf32e78c4877d69  validation_artifacts/assembly_261110_stage2a_step4d/walk/front.mp4
a5ae1fac8dc0f2f0f92f444ca0a1670ad4453785bc6aba3284864425711a9242  validation_artifacts/assembly_261110_stage2a_step4d/walk/side.mp4
~~~

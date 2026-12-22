# Step 2A-6 | Body-local mimic, 001828 at 0.7x

Both final frame-zero trials ended on tilt. Retain [3b](../assembly_261110_stage2a_step3b/REPORT.md) as comparison (3.56 / 3.00 s). No promotion. In the first second Isaac / MuJoCo advanced only 40.06 / 31.17 mm against 155.93 mm, then reversed. The combined change did not solve walking. This single seed cannot isolate which term caused the regression.

Fresh seed 42, 4096 environments, 3000 updates, save interval 500. Only final evaluated. Locked mass_v2, AssemblyServo, 10/5 ms delays, RSI, next-frame residual and 42 mm / -50 penalty. Shared 130-value target with body gravity, z and body linear/angular velocities. Local gravity, speed, yaw rate and five body offsets replace absolute pose tracking. Deviation uses height and joint error only. Nominal and 347 frame probe passed (226 / 229), initial obs/action max errors 4.77e-7 / 5.22e-8.

|Update|Steps|% of 347|Reward|Std|Tilt %|Deviation %|End %|Timeout %|Low %|Torso %|
|---|---|---|---|---|---|---|---|---|---|---|
|500|49.76|14.34|9.48|0.22|63.25|51.75|8.16|0.00|0.00|0.00|
|1000|67.63|19.49|12.27|0.23|43.02|68.36|9.25|0.00|0.00|0.00|
|1500|73.27|21.12|13.09|0.24|32.54|74.58|10.21|0.00|0.00|0.00|
|2000|85.59|24.67|14.79|0.25|30.05|75.92|10.16|0.00|0.00|0.00|
|2500|84.81|24.44|14.65|0.25|30.24|72.58|11.52|0.00|0.00|0.00|
|3000|79.95|23.04|13.99|0.25|29.53|73.36|11.09|0.00|0.00|0.00|

Flags overlap. RSI end is not full completion. Reward scales differ from 3b.

|Engine|Valid s|Completion % over 6.92 / 6.94|Forward / matched ref mm|Lower14 / upper16 MAE rad|Leg / upper saturation %|Signed yaw degrees first second / remainder|
|---|---|---|---|---|---|---|
|isaac|1.16|16.76 / 16.71|-47.88 / 179.76|0.07266 / 0.03694|0.369 / 0.108|+15.87 / +18.17|
|mujoco|1.12|16.18 / 16.14|-36.12 / 173.73|0.07390 / 0.03653|1.658 / 0.335|+16.81 / +22.96|

MuJoCo S74x33 + ServoBank zero-shot: 122/1131 foot-contact ticks in 27 runs. Minimum signed world / heading lateral gaps -15.33 / 16.70 mm.

[Metrics](walk/final.json) | [Checks](walk/verified.json) | [Isaac Fz](walk/isaac_fz.csv) | [Audit](audit.json) | [Reference ranges](reference.log)

Server H.264 front and side, 57 frames each at 50 Hz. SHA256 below.

~~
c27d65ff5cc681f1565c113d1981fd005828a5160b24d1d6a0b23f888b52f6de  walk/front.mp4
7c7164731c51ac54ea7c2b3c29ab38998ad2dc4427d8a56e0aaeb454de33fc86  walk/side.mp4
~~~

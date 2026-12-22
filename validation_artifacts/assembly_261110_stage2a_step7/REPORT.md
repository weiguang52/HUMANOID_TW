# Step 2A-7 | 001828 at 0.45x

Keep [3b](../assembly_261110_stage2a_step3b/REPORT.md). Slowing the reference alone failed to improve frame-zero walking. This supports reviewing upper/lower decoupling next, without establishing a unique failure cause. Paused for review.

Pinned f2977db1 world-frame task, 42 mm / -50, root rotation 2, mass_v2, AssemblyServo, 10/5 ms delays, RSI and next-frame residual. Reproduced the 0.7x root, joints and foot geometry exactly. Only motion rate changed, with checkpoint interval 500 for recovery. Episode limit 20 s. Nominal and 539-frame probe passed, dimensions 221/224, initial obs/action maxima 4.77e-7 / 5.96e-8.

## CPU reference checks

|Rate|Frames / span s|Lowest sole range mm|SAT overlaps|Min lateral mm / penalized frames|Left wrist peak rad/s / available %|Left knee peak rad/s / available %|RNE leg / upper Nm|CoM outside / single|Signed mm min / median / max|
|---|---|---|---|---|---|---|---|---|---|
|0.7|347 / 6.92|0.15 to 0.15|0|36.20 / 33|5.489 / 15.55|4.416 / 32.06|0.0891 / 0.1410|252 / 326|-12.19 / 10.34 / 101.41|
|0.45|539 / 10.76|0.15 to 0.15|0|36.24 / 53|3.637 / 44.04|2.875 / 55.76|0.0678 / 0.1151|386 / 505|-12.26 / 10.14 / 101.60|

No penetration or unsupported frame at 2 mm tolerance. Single support uses opposite sole above 2 mm. Positive distance is outside the projected S74x33 sole hull, a static diagnostic only. Torque fractions use 1 - speed/6.5 at peak reference speed, not measured torque. RNE includes armature and excludes ground reactions.

|Rate|Body v XYZ m/s min to max|Body omega XYZ rad/s min to max|
|---|---|---|
|0.7|-0.0928, 0.0000, -0.0964 to 0.0861, 0.2970, 0.1297|0.0000, 0.0000, -0.4124 to 0.0000, 0.0000, 0.6033|
|0.45|-0.0632, -0.0141, -0.0660 to 0.0560, 0.1925, 0.0896|0.0000, 0.0000, -0.2651 to 0.0000, 0.0000, 0.3878|

## Fresh seed 42, 4096 environments

|Update|Steps|% of 539|Reward|Std|Tilt %|Deviation %|End %|Timeout %|Low %|Torso %|
|---|---|---|---|---|---|---|---|---|---|---|
|500|44.50|8.26|7.04|0.24|6.45|90.49|4.01|0.00|0.00|0.00|
|1000|59.67|11.07|9.34|0.24|3.74|92.18|5.15|0.00|0.00|0.00|
|1500|71.20|13.21|10.72|0.25|1.89|93.66|5.32|0.00|0.00|0.00|
|2000|92.02|17.07|13.66|0.25|1.41|94.08|5.26|0.00|0.00|0.00|
|2500|108.59|20.15|15.76|0.26|1.40|93.85|5.20|0.00|0.00|0.00|

Flags overlap. RSI end does not imply full playback. Deviation dominated training, while both final deterministic trials ended on tilt (0.860 / 0.926 s).

## Final update 2500 only

|Engine|3b valid s|Slow valid s|% over 10.76 / 10.78 s|Forward / matched ref mm|Signed mean yaw deg|Lower / upper MAE rad|Leg / upper saturation %|
|---|---|---|---|---|---|---|---|
|Isaac Lab|3.56|0.84|7.81 / 7.79|1.51 / 79.05|+3.12|.05677 / .04563|.850 / .298|
|MuJoCo S74x33 + ServoBank|3.00|0.92|8.55 / 8.53|48.70 / 85.45|-4.62|.05701 / .04587|.466 / .272|

Zero-shot foot contact 0/926 ticks, zero runs. Minimum world / heading gap 13.74 / 13.24 mm. Playback ended before the baseline first contact, so this does not demonstrate improved collision avoidance.

[Metrics](walk/final.json) | [Verification](walk/verified.json) | [Isaac 50 Hz Fz](walk/isaac_fz.csv) | [Audit](audit.json)

Server H.264 videos, 47 frames each at 50 fps. SHA256 and repository-relative paths

~~
08ebe4612c35b5906352986a16ef206ee20b316fb8cec9ed37fc74d48221db46  validation_artifacts/assembly_261110_stage2a_step7/walk/front.mp4
322f0b569f048fc7891e8d04a43a4c20ae298d9d75accb782a41e0b683334629  validation_artifacts/assembly_261110_stage2a_step7/walk/side.mp4
~~~

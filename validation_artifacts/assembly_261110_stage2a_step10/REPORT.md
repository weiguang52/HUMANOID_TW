# Step 2A-10 | Two independent 46 mm trials

All four evaluations completed without falling. Hold Stage 2A open. Clip A missed the 90% forward criterion in both engines. Clip B demonstrated recipe reuse with independent training, not transfer of a single trained policy.

Two sequential v26 seed0 transfers (SHA256 99d0e05389736d755935ca8c8d9be6a3882c365645bd9d2c8ea8bbdddb017de9), seed42, 4096 environments, 3000 updates each, save interval 500, final only. Step 9 configuration except 42 to 46 mm at -50. Nominal minimum 49.994 mm, zero penalty, no fallback. Zero-update obs/action maxima 4.77e-7 / 1.68e-7 (A) and 4.77e-7 / 8.94e-8 (B). Episode limit 20 s.

[008293 CPU check](physical0.45.json): 488 frames, 9.74 s, peak joint speed 3.742 rad/s below 6.5. No SAT overlaps. Body XYZ velocity ranges [-.0733,.0743], [-.0613,.1910], [-.1059,.0876] m/s. Roll and pitch rates zero, yaw rate [-.2111,.1560] rad/s.

[Step 9](../assembly_261110_stage2a_step9/REPORT.md) vs A: MuJoCo foot contact dropped from 111 to 1 tick, but forward progress fell from 797 to 657 mm and mean yaw error rose from 11.03 to 22.64 degrees. Review the clearance versus tracking tradeoff before promotion. One seed only.

One fixed initial yaw correction, no per-frame fitting. Swing frames require one sole above 10 mm and the other at most 2 mm. Training uses random starts, so end flags are distinct from frame-zero completion.

## 001828 at 0.45x

|Engine|Seconds / completion|L/R peak mm|L/R swing frames / changes|Forward vs ref mm / %|Yaw mean/max deg|Upper MAE rad|Hands L/R mm|Leg/upper saturation %|
|---|---|---|---|---|---|---|---|---|
|isaac|10.76 / 100.0%|21.05 / 20.32|127 / 141 / 51|676.36 / 867.34 / 77.98%|15.32 / 30.89|0.04713|6.50 / 6.08|0.3319 / 0.0000|
|mujoco|10.76 / 100.0%|20.65 / 20.60|124 / 142 / 49|657.41 / 867.34 / 75.80%|22.64 / 44.05|0.04709|6.51 / 6.02|0.3452 / 0.0116|

MuJoCo sole contact 1/10760 ticks, inclusive ms intervals [[1802, 1802]]. Minimum heading gap 36.45 mm. [Isaac 50 Hz forces](001828.csv).

|Update|Steps|Reward|Std|Low %|Tilt %|Torso %|End %|
|---|---|---|---|---|---|---|---|
|500|292.66|81.14|0.16|0.00|1.78|0.00|98.29|
|1000|269.90|83.66|0.13|0.00|1.06|0.00|98.96|
|1500|221.79|71.59|0.12|0.00|0.54|0.00|99.46|
|2000|256.18|85.19|0.11|0.00|0.39|0.00|99.61|
|2500|284.09|97.03|0.10|0.00|0.29|0.00|99.71|
|3000|268.43|92.70|0.09|0.00|0.53|0.00|99.47|

Server H.264 at 50 fps, SHA256 and paths

~~~
539 frames 4fa6edc8f5ff0a32c5844d7b0f3aa3fe8e81cf644b10abc1b082d4f07ae59f8e validation_artifacts/assembly_261110_stage2a_step10a/walk/front.mp4
539 frames 3c6d818be09ec641136e349180e848c3f922b8f7db3e9e753c1d47085ce48ba4 validation_artifacts/assembly_261110_stage2a_step10a/walk/side.mp4
~~~

## 008293 at 0.45x

|Engine|Seconds / completion|L/R peak mm|L/R swing frames / changes|Forward vs ref mm / %|Yaw mean/max deg|Upper MAE rad|Hands L/R mm|Leg/upper saturation %|
|---|---|---|---|---|---|---|---|---|
|isaac|9.74 / 100.0%|21.34 / 22.07|113 / 100 / 36|729.14 / 833.19 / 87.51%|1.61 / 4.15|0.04893|6.11 / 10.15|0.2347 / 0.0128|
|mujoco|9.74 / 100.0%|21.21 / 22.10|112 / 101 / 36|732.14 / 833.19 / 87.87%|2.83 / 5.36|0.04894|6.10 / 10.14|0.2493 / 0.0000|

MuJoCo sole contact 0/9740 ticks, inclusive ms intervals []. Minimum heading gap 39.81 mm. [Isaac 50 Hz forces](008293.csv).

|Update|Steps|Reward|Std|Low %|Tilt %|Torso %|End %|
|---|---|---|---|---|---|---|---|
|500|266.79|79.05|0.14|0.00|0.22|0.00|99.78|
|1000|234.69|75.79|0.11|0.00|0.11|0.00|99.89|
|1500|237.81|79.72|0.10|0.00|0.10|0.00|99.90|
|2000|224.78|77.23|0.09|0.00|0.09|0.00|99.91|
|2500|248.07|86.51|0.08|0.00|0.00|0.00|100.00|
|3000|246.25|86.68|0.08|0.00|0.00|0.00|100.00|

Server H.264 at 50 fps, SHA256 and paths

~~~
488 frames 24a8c2a27066e5443f77f45017fee4d633d750102b448856af35ff925d211a47 validation_artifacts/assembly_261110_stage2a_step10b/walk/front.mp4
488 frames 0d7f259cb4c4f1738c0ca08d4df6385799c133e681869491e29c3f396159494c validation_artifacts/assembly_261110_stage2a_step10b/walk/side.mp4
~~~

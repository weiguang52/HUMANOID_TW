# Step 2A-9 | Warm-started split locomotion

Both final trials completed 539 frames without falling. Alternating foot lift, forward progress and aligned yaw improved over [Step 8](../assembly_261110_stage2a_step8/REPORT.md). Foot-foot contact returned. Hold for review.

## Protocol and update zero

001828 at 0.45x, seed 42, 4096 environments, 3000 updates. Save every 500, evaluate only the final trained checkpoint. Same Step 8 control, observations, reset and physics. Linear 3.5 to 5, yaw 2.65 to 4, clearance 3 to 5. Combined intervention, one seed and one clip.

Frozen v26 seed0 SHA256 99d0e05389736d755935ca8c8d9be6a3882c365645bd9d2c8ea8bbdddb017de9 verified. Copied 101/104 actor/critic input columns, zeroed 64 new columns, copied hidden layers, biases, critic output and 14 leg output rows. Zeroed upper 16 rows and biases. No normalizer. Fresh optimizer and configured std 0.20. Finite forward checks passed. Zero-update initial observation/action max differences 4.77e-7 / 1.68e-7.

Before PPO both retained 1.22 s and tilted at 1.24 s. Left/right peaks 13.12/3.97 mm Isaac, 10.96/3.93 mm MuJoCo. No alternation yet.

|Update|Steps|% of 539|Reward|Std|Low %|Tilt %|Torso %|End %|
|---|---|---|---|---|---|---|---|---|
|500|260.49|48.33|72.78|0.16|0.00|1.18|0.00|98.82|
|1000|259.70|48.18|79.96|0.13|0.00|0.82|0.00|99.18|
|1500|257.56|47.78|81.81|0.11|0.00|0.86|0.00|99.21|
|2000|282.37|52.39|91.80|0.11|0.00|0.98|0.00|99.02|
|2500|285.55|52.98|95.32|0.10|0.00|0.43|0.00|99.57|
|3000|256.46|47.58|87.09|0.10|0.00|0.63|0.00|99.37|

Training uses random starts. End flags do not measure full playback.

## Deterministic playback from frame zero

|Metric|Isaac 8|Isaac 9|MuJoCo 8|MuJoCo 9|
|---|---:|---:|---:|---:|
|Valid seconds (100% each)|10.76|10.76|10.76|10.76|
|Left / right clearance mm|7.98 / 4.20|21.22 / 21.87|7.36 / 3.49|21.25 / 21.66|
|Left / right swing frames|0 / 0|89 / 161|0 / 0|88 / 151|
|Swing side changes|0|45|0|43|
|Aligned forward mm vs 867.34|595.43|790.24|602.72|797.25|
|Aligned yaw mean / max deg|19.54 / 38.72|5.92 / 14.92|19.41 / 38.12|11.03 / 24.14|
|Aligned XY mean distance mm|208.90|73.41|209.53|85.55|
|Upper 16 MAE rad|.04827|.04606|.04832|.04597|
|Local left / right hand error mm|7.86 / 6.53|6.69 / 7.25|7.88 / 6.55|6.71 / 7.22|
|Leg / upper saturation %|.053 / 0|.186 / 0|0 / 0|.305 / 0|
|Maximum tilt deg|6.64|6.20|6.96|8.16|

Same fixed initial yaw correction as Step 8 (-90.002 deg initial offset), no per-frame fit. Swing requires clearance above 10 mm and opposite sole at most 2 mm. Step 8 single_frames counts right swing only. Combined geometric single support totals 250 / 239 frames. The right side stays raised longer.

MuJoCo S74x33 + ServoBank zero-shot: foot-foot contact increased from 0 to 111/10760 ticks (1.03%). Two runs at 1354-1463 ms inclusive and 1796 ms. Minimum heading lateral gap fell from 39.11 to 33.81 mm. Signed world X minimum -28.28 mm varies with heading. Inspect these contacts before promotion. Right hand error and leg saturation also rose.

[Metrics](walk/final.json) | [Alignment](heading.json) | [Lifts](lifts.json) | [Checks](walk/verified.json) | [50 Hz Fz](walk/isaac_fz.csv) | [Contact audit](audit.json)

Server H.264 videos, 539 decoded frames each at 50 fps. SHA256 and repository-relative paths

~~
116b3439fc34a63e2bd6e5c8d0ca6834f5c6c012357b7adf4be4358af5971ba0  validation_artifacts/assembly_261110_stage2a_step9/walk/front.mp4
077b58800cb8019ec5a3bf21520bb7894951fe5d9a8e407c10a2681aa73a6730  validation_artifacts/assembly_261110_stage2a_step9/walk/side.mp4
~~~

# Step 2A-4b | 001828 at 0.7x

**Reject rotation weight 4.** Both engines failed on tilt before the baseline's first foot contact at 2.350 s. Zero contacts in this shorter trial do not demonstrate prevention. No further training launched.

Independent seed42, 4096 environments, 2500 updates from scratch, final checkpoint only. Pinned f2977db1 execution tree, identical reference hash and single coefficient diff 2 to 4. Same feet term (42 mm, -50), physics, RSI, residual, other rewards and 10/5 ms delays. Zero PPO checks passed for 347 frames, nominal standing and first observation/action alignment. Time starts at frame zero. No reset frames counted.

|Engine / rotation|Valid s|% of 6.92 / 6.94 s|Forward / matched ref m|Lower14 / upper16 MAE rad|Leg / upper stall %|
|---|---:|---:|---:|---:|---:|
|Isaac 2|3.56|51.45 / 51.30|.541 / .591|.07294 / .03651|1.926 / .246|
|Isaac 4|1.22|17.63 / 17.58|.036 / .194|.08294 / .04459|3.044 / .307|
|MuJoCo 2|3.00|43.35 / 43.23|.649 / .500|.06409 / .03877|1.286 / .375|
|MuJoCo 4|1.14|16.47 / 16.43|.049 / .176|.08412 / .04429|2.757 / .219|

6.92 s spans 346 intervals, 6.94 s counts 347 samples. Metrics cover valid prefixes only. Stall sampled at 50 Hz within 1e-6 Nm of cap. Tilt stops triggered at 1.240 / 1.145 s.

## Signed heading error in degrees

|Engine / rotation|0-1 s|1-2 s|2-3 s|First absolute >10 / >20 s|
|---|---:|---:|---:|---|
|Isaac 2|+15.38|+35.40|+36.91|.38 / .56|
|Isaac 4|+7.64|-1.03 through 1.22|unavailable|.46 / never observed|
|MuJoCo 2|+4.90|+15.96|+10.86|.733 / 1.359|
|MuJoCo 4|+1.49|-48.25 through 1.14|unavailable|.326 / .952|

Means use 50 Hz poses including interval endpoints. Crossings use 50 Hz Isaac and 1 kHz MuJoCo. First-second absolute mean improved in Isaac (15.76 to 7.68) but worsened in MuJoCo (5.39 to 6.85). Signed cancellation hides the latter reversal. First-second forward motion was only 59 / 44 mm versus 156 mm expected. Left hip pitch reached 0.57 Nm on 23 / 25 samples in that second.

MuJoCo sole contact changed from 198/3013 ticks in six runs to 0/1145 in zero runs. Minimum heading-projected center gap fell from 29.38 to 21.00 mm. The baseline also had zero contacts through 1.145 s. The candidate lagged by 50 mm at 0.726 s and exceeded 15 degrees chest tilt at 0.825 s. Rotational tracking constrains roll and pitch as well as yaw. Inspect early hip saturation and the loss of forward motion before selecting another test. One seed cannot isolate the mechanism.

## Evidence

[Metrics](walk/final.json) · [Checks](walk/verified.json) · [Segments and contacts](audit.json) · [Isaac Fz](walk/isaac_fz.csv) · [Baseline](../assembly_261110_stage2a_step3b/REPORT.md)

Server MP4 files under walk/, H.264 800x600 at 50 fps, 58 decoded frames each. SHA256 values follow.

~~text
7be66476f6337bd455c664c369e5da46b94152a4bbd7191caac99ab6c20eeb8a  validation_artifacts/assembly_261110_stage2a_step4b/walk/front.mp4
e9f0804cd2470e0e70fa82935988ebd73dd2e3d463d3a1ac08fdce9ee57ebd7e  validation_artifacts/assembly_261110_stage2a_step4b/walk/side.mp4
~~~

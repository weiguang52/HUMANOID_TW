# Step 2A-8 | Split locomotion and upper-body tracking

Both engines completed 539 frames (10.76 s) without falling. This improves on the 0.45x full-body trials (0.84 / 0.92 s). Walking fidelity remains limited: right sole peak clearance was 4.20 / 3.49 mm versus 38.07 mm reference. No promotion. Paused for review.

## Protocol

001828 at 0.45x, fresh seed 42, 4096 environments, 3000 updates, save interval 500, final checkpoint only. Frozen v26 configuration and default-offset legs with 0.06 rad/step slew. Native +Y/-X converted to forward/left commands, gated phase retained. Upper 16 use next-frame residuals and 64 preview values. Nominal base and legs, upper-only RSI. No symmetry, push, upper default penalty, leg imitation or deviation cutoff. Training stops on low, tilt, torso contact or reference end. Evaluation loop stops at last frame. No world pose observation.

Zero-update probe: 539 resets, no separation penalty, NOMINAL_OK, 165/168 policy/critic. Initial Isaac vs MuJoCo observation/action errors 4.77e-7 / 7.82e-8. Effective training weights:

`linear` 3.5, `yaw` 2.65, `alive` 0.5, `vertical` -2.0, `roll_pitch_velocity` -0.5, `orientation` -2.0, `height` -10.0, `acceleration` -2.5e-07, `action_rate` -0.02, `limits` -5.0, `effort` -0.05, `gait` 2.0, `clearance` 3.0, `foot_flat` -0.5, `slip` -0.1, `nonfoot_contact` -1.0, `feet_too_near` -50.0, `upper_q` 4.0, `upper_v` 0.5, `hands` 2.0

|Update|Steps|% of 539|Reward|Std|Low %|Tilt %|Torso %|End %|
|---|---|---|---|---|---|---|---|---|
|500|248.15|46.04|48.94|0.19|0.00|3.44|0.00|96.56|
|1000|226.53|42.03|47.89|0.16|0.00|1.27|0.00|98.77|
|1500|299.19|55.51|63.93|0.15|0.00|1.56|0.00|98.49|
|2000|259.29|48.11|56.54|0.14|0.00|0.64|0.00|99.38|
|2500|270.41|50.17|60.16|0.13|0.00|1.40|0.00|98.60|
|3000|275.13|51.04|61.49|0.13|0.00|3.26|0.00|96.83|

Flags can overlap. Random starts shorten training episodes. Deterministic playback starts at frame zero.

## Final evaluation

|Engine|Valid s / completion|Upper MAE rad|Local left / right hand mean distance mm|Leg / upper saturation %|
|---|---|---|---|---|
|Isaac Lab|10.76 / 100%|0.04827|7.86 / 6.53|0.0531 / 0|
|MuJoCo zero-shot|10.76 / 100%|0.04832|7.88 / 6.55|0 / 0|

MuJoCo S74x33 + ServoBank foot-foot contacts 0/10760 ticks, zero runs. Minimum heading lateral gap 39.11 mm. World X signed gap -21.94 mm depends on heading.

### Coordinate audit

The nominal reset has yaw -90.002 degrees relative to the reference. World +Y therefore measures a different direction than robot forward. Both raw results and a single frame-zero rigid yaw correction are below. No per-frame fitting, retraining or trajectory edits. Reference forward 867.34 mm.

|Engine|Raw +Y mm|Raw mean abs yaw error deg|Aligned forward mm|Aligned mean / max abs yaw error deg|Aligned mean XY distance mm|
|---|---|---|---|---|---|
|Isaac|124.38|70.46|595.43|19.54 / 38.72|208.90|
|MuJoCo|141.94|70.59|602.72|19.41 / 38.12|209.53|

Only about 69% of reference forward displacement was achieved after alignment. Single seed and one clip. Recommend reviewing low clearance and heading tracking before broader training.

[Raw](walk/final.json) | [Alignment](heading.json) | [Checks](walk/verified.json) | [50 Hz Fz](walk/isaac_fz.csv) | [Contact audit](audit.json)

Server videos, H.264 800x600 at 50 fps, 539 decoded frames each. SHA256 and repository-relative paths

~~
3fed439dd4ecdc54ac80a4cdba9aca0eea7c2276c7feb4ead37c63e1dde097d2  validation_artifacts/assembly_261110_stage2a_step8/walk/front.mp4
165f74ea9e220c0d79cbe65c1af7121361147374099e10ef3c644ba286ea2a66  validation_artifacts/assembly_261110_stage2a_step8/walk/side.mp4
~~~

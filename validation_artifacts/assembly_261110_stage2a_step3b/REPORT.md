# Step 2A-3b · Walking debut and low-kick ablation

**Neither final policy completed the action.** Both engines terminated both tasks on excessive tilt. Keep the original defaults. The walking policy made forward progress but deviated from the commanded heading and had inter-foot contact in MuJoCo. Lowering the horizontal tracking coefficient increased pre-lift load on the left in MuJoCo, but the center of mass (CoM) moved past the front of the left sole.

## Protocol

Independent seed 42 runs from scratch, 4096 environments, 24 steps per update. Only final weights evaluated, deterministic frame zero in Isaac Lab and zero-shot MuJoCo with S74x33 and ServoBank. Unchanged mass_v2 physics, 10/5 ms command/sensor delays, RSI and next-frame residual. All 4500 training audit records passed finite and timing checks. No additional clips trained.

The last valid 50 Hz sample excludes the reset. Completion in the tables uses the interval from first to last reference timestamp. Force logs include the raw reset reading, excluded from load statistics. Saturation is sampled at control boundaries and can miss transient peaks. All tracking errors are calculated only on retained samples.

## 001828 × 0.7 · 2500 updates

Unchanged default Mimic rewards. All 347 RSI frames passed. Before PPO the first observation and action differences were 4.77e-7 and 6.71e-8. Nominal standing separation 49.994–49.995 mm gave zero penalty. Per [maintainer clarification](https://github.com/weiguang52/HUMANOID_TW/issues/24#issuecomment-7883899130), the 33 dynamic frames inside the 42 mm soft buffer were retained. Minimum reference separation 36.20 mm, no reference box overlap, weight −50 unchanged.

| Engine | Valid time | Completion over 6.92 s | Time / 6.94 s nominal | Tilt stop | Forward / matched reference | XY path / matched reference |
|---|---:|---:|---:|---:|---:|---:|
| Isaac Lab | 3.56 s | 51.45% | 51.30% | 3.580 s | 0.541 / 0.591 m | 0.698 / 0.620 m |
| MuJoCo | 3.00 s | 43.35% | 43.23% | 3.013 s | 0.649 / 0.500 m | 0.747 / 0.527 m |

347 samples occupy 6.94 s of video but span 346 intervals (6.92 s). Full reference forward displacement is 0.872 m along initial +Y and horizontal path length is 0.928 m. Extra path length includes drift and tipping.

| Engine | Lower 14 / upper 16 MAE rad | XY mean / max mm | Heading mean / max deg | Peak chest / base deg | Leg / upper stall % |
|---|---:|---:|---:|---:|---:|
| Isaac Lab | 0.07294 / 0.03651 | 154.14 / 376.20 | 27.86 / 42.65 | 42.59 / 40.23 | 1.926 / 0.246 |
| MuJoCo | 0.06409 / 0.03877 | 65.55 / 219.61 | 15.06 / 56.47 | 44.24 / 44.03 | 1.286 / 0.375 |

MuJoCo registered sole-box contact on **198/3013 physics ticks (6.57%)**. The geometric reference check alone could not predict the executed contacts. Inspect heading drift and actual foot placement near the first contact before expanding the curriculum.

[Walking metrics](walk/final.json) · [Verification](walk/verified.json) · [Isaac force samples](walk/isaac_fz.csv)

## 000433 × 0.7 · 2000 updates

Only the XY coefficient changed from 1.0 to 0.25. The 147-frame reference was byte-identical to Step 2A-2. Both engines lost balance before the 157.61 mm reference peak at 1.66 s. MuJoCo had 0/1404 sole-pair contact ticks.

| Engine | Previous valid time | New valid time / 2.92 s | Tilt stop | Right peak / max pointwise error | Max horizontal excursion |
|---|---:|---:|---:|---:|---:|
| Isaac Lab | 1.32 s | 1.40 s (47.95%) | 1.420 s | 68.15 / 85.33 mm | 302.74 mm |
| MuJoCo | 1.44 s | 1.40 s (47.95%) | 1.404 s | 79.87 / 85.73 mm | 324.42 mm |

Lift is the first right sole clearance above 10 mm. Left load share sums vertical forces over the preceding 10 samples (200 ms). At lift, the new policies carried 100% of the measured load on the left. Coordinates are relative to the nominal left sole center, positive right and forward, with bounds ±16.5 and ±37 mm. CoM projection is a diagnostic, not a dynamic balance criterion.

| Engine | XY | Lift | Pre-lift left share | CoM lateral / forward mm | Past front edge |
|---|---:|---:|---:|---:|---:|
| Isaac Lab | 1.00 | 1.04 s | sparse log | +36.79 / −6.16 | 0 |
| Isaac Lab | 0.25 | 1.02 s | 100.0% | +25.90 / +65.81 | 28.81 mm |
| MuJoCo | 1.00 | 1.04 s | 45.0% | +20.10 / +6.49 | 0 |
| MuJoCo | 0.25 | 1.02 s | 83.8% | −10.65 / +66.17 | 29.17 mm |

![Measured load and center of mass during kick](kick/transfer.svg)

Across the same 67 samples through 1.32 s, changing XY from 1 to 0.25 increased mean root tracking error from 44.94 to 60.34 mm in Isaac and 30.35 to 64.93 mm in MuJoCo. Mean right-foot height error fell from 6.20 to 5.07 mm and 5.36 to 4.28 mm respectively. Both joint groups tracked worse. The failure changed from backward to forward. Separate fore/aft control from lateral transfer in any subsequent ablation.

[Original](../assembly_261110_stage2a_step2/final.json) · [Common window](kick/comparison.json) · [Kick metrics](kick/final.json) · [Verification](kick/verified.json) · [Isaac forces](kick/isaac_fz.csv) · [Support traces](kick/support.csv)

## Verified videos

Server paths are relative to this report directory. All four MP4 files decoded as H.264 at 800×600, 50 fps, including the last valid pose. Front and side views share the same recorded MuJoCo trajectory.

| File | Frames | SHA256 |
|---|---:|---|
| walk/front.mp4 | 151 | `a4060116560bfebb9e09205540b090585f05e216dede84fbb93fe9204bb58800` |
| walk/side.mp4 | 151 | `bdcc9bd5aa7231785a0b020dfdbd7f79fe3a48e7adf0b478b8bd27bd1ddfbd83` |
| kick/front.mp4 | 71 | `002ce9e1897c655e946f1906a588b7a73ad9e3a8d20fbfab72e27a35418281d9` |
| kick/side.mp4 | 71 | `eee3c68d98eb0317eb20b25062be3a0c8f893bddd301394242940c14ede9ab8d` |

Run scripts/assembly_261110_stage2a/verify_step3b.py with argument walk or kick in the server CPU environment to check the archived runs. Single seed only. Paused for review.

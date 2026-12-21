# Step 2A-4c | 001828 at 0.7x

**Reject the -100 candidate.** Both engines reached the tilt limit before one second. Retain -50 and rotation 2 as the comparison baseline. Neither policy completes the clip.

The pinned baseline and hash-checked reference were reused. Only feet_too_near weight changed from -50 to -100 at 42 mm. Rotation stayed 2. Seed42 from scratch, 4096 environments, 2500 updates, deterministic frame-zero evaluation of final weights only. Nominal standing, 347 reset frames and zero-update alignment passed. Unchanged mass_v2, servos, 10/5 ms delays, RSI and next-frame residual. No other training.

| Engine / weight | Valid s | Completion % over 6.92 / 6.94 s | Forward / matched reference mm | Lower14 / upper16 MAE rad | Leg / upper stall % |
|---|---:|---:|---:|---:|---:|
| Isaac -50 | 3.56 | 51.45 / 51.30 | 541 / 591 | .07294 / .03651 | 1.926 / .246 |
| Isaac -100 | .76 | 10.98 / 10.95 | 93.08 / 110.39 | .06905 / .04735 | .564 / 0 |
| MuJoCo -50 | 3.00 | 43.35 / 43.23 | 649 / 500 | .06409 / .03877 | 1.286 / .375 |
| MuJoCo -100 | .84 | 12.14 / 12.10 | 79.67 / 124.78 | .06537 / .04561 | .340 / 0 |

347 samples span 346 intervals. Last valid samples exclude resets. Failure triggers were .780 / .852 s. Errors and stall rates cover unequal retained prefixes. Stall is measured at 50 Hz at the torque cap.

## Heading and contacts

| Engine / weight | Signed mean yaw 0-1 s | 1-2 s | 2-3 s | First absolute >10 / >20 degrees |
|---|---:|---:|---:|---|
| Isaac -50 | +15.38 | +35.40 | +36.91 | .38 / .56 s |
| Isaac -100 | +7.44 through .76 s | unavailable | unavailable | .50 / .64 s |
| MuJoCo -50 | +4.90 | +15.96 | +10.86 | .733 / 1.359 s |
| MuJoCo -100 | -21.38 through .84 s | unavailable | unavailable | .418 / .488 s |

Yaw means use 50 Hz samples. MuJoCo crossings and gaps use 1 kHz. No contact in 852 ticks, zero runs and no first event. Baseline recorded 198/3013 ticks in six runs starting at 2.350 s. Both had zero contact in the first 852 ticks. During that matched interval minimum world X / heading-projected center gap fell from 33.63 / 29.38 to 15.35 / 25.47 mm. Full baseline minima were 12.65 / 29.38 mm. Small projected gaps alone do not imply collision.

## Common first 0.76 seconds

Mean absolute yaw changed from 12.45 to 8.66 degrees in Isaac but 3.96 to 17.65 degrees in MuJoCo. Forward displacement fell from 126.71 to 93.08 mm and 131.77 to 88.67 mm respectively. At the separate near-stall threshold of 0.57 Nm, neither engine recorded any hip samples in either case at 50 Hz. Isaac ankle pitch counts remained two per side. MuJoCo changed from two per side to zero left and three right. No complete first second exists for the candidate. The result does not establish a contact or saturation improvement. Pause for review.

[Metrics](walk/final.json) | [Verification](walk/verified.json) | [Isaac Fz](walk/isaac_fz.csv) | [Audit](audit.json) | [Baseline](../assembly_261110_stage2a_step3b/REPORT.md)

Server videos, H.264 800x600 at 50 fps, 43 decoded frames each. SHA256 below.

~~text
a312c658a69d562eaa78af5ea2dc1dcaf4068afe931a789b28a1ccf346b2861e  validation_artifacts/assembly_261110_stage2a_step4c/walk/front.mp4
e73c746b360b562fde7c2eee28b13e90d8d4dc571b2db299969acb5480d05c73  validation_artifacts/assembly_261110_stage2a_step4c/walk/side.mp4
~~~

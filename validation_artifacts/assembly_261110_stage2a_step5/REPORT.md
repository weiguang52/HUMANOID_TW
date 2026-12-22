# Step 2A-5 | 001828 at 0.7x, 6000 updates

Both frame-zero trials ended on tilt earlier than [3b](../assembly_261110_stage2a_step3b/REPORT.md) (3.56 s Isaac, 3.00 s MuJoCo). Keep the comparison baseline. No promotion or additional motion training.

[Budget diff](config.diff): 2500 to 6000 only. Same derived trajectory, mass_v2, rotation 2, separation 42 mm / -50, servo delays 10/5 ms, RSI and next-frame residual. Seed 42, 4096 environments. Probe reproduced 33/347 penalized frames.

**Recovery exception authorized by user.** After interruption at 5842, restored only this run's model_4000.pt (SHA256 c86dc17493f62084bfb8d82a54eb2fdc524524ee97c55501e2d09c154df38ea5), actor, critic, Adam step 80020 and LR 1e-5. Retained 4001 updates and added 1999, ending at Adam step 120000. Simulator and RNG continuity was lost. Raw logs preserved separately. Combined counters exclude the abandoned tail. Only the final model was evaluated.

## Training snapshots

|Update|Steps|% of 347|Reward|Noise std|Tilt %|Deviation %|End %|Timeout %|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|500|40.59|11.70|6.58|0.23|9.81|86.57|5.79|0.00|
|1000|53.59|15.44|8.12|0.23|4.49|91.16|5.96|0.00|
|1500|56.78|16.36|8.21|0.24|4.38|90.73|6.40|0.00|
|2000|68.23|19.66|9.75|0.24|3.41|90.39|7.68|0.00|
|2500|75.20|21.67|10.67|0.25|2.95|86.02|12.81|0.00|
|3000|67.42|19.43|9.81|0.25|3.19|84.16|13.61|0.00|
|3500|77.53|22.34|10.99|0.26|2.35|84.16|14.45|0.00|
|4000|68.65|19.78|9.81|0.26|3.70|84.20|13.26|0.00|
|4500|88.20|25.42|12.11|0.26|2.87|83.87|14.27|0.00|
|5000|91.84|26.47|12.99|0.27|2.78|84.78|13.69|0.00|
|5500|94.20|27.15|13.41|0.27|2.14|85.71|13.08|0.00|
|6000|78.31|22.57|11.03|0.28|1.68|86.49|12.79|0.00|

Flags overlap. Low and torso contact were zero at all snapshots. RSI can start near the end, so end does not measure full playback. Length and reward fell from 94.20 and 13.41 at 5500 to 78.31 and 11.03 at 6000. No clear plateau or evidence of full-clip convergence. Deviation dominated training terminations.

## Final deterministic playback from t=0

|Engine|Valid s|Completion % over 6.92 / 6.94 s|Forward / same-prefix reference mm|Lower14 / upper16 MAE rad|Leg / upper saturation %|Signed yaw error degrees, 0-1 s / 1 s to last valid|
|---|---:|---:|---:|---:|---:|---:|
|Isaac Lab|1.54|22.25 / 22.19|63.82 / 232.19|.10475 / .04365|2.690 / 0|+6.40 / -6.04|
|MuJoCo S74x33 + ServoBank zero-shot|1.78|25.72 / 25.65|321.63 / 268.48|.10267 / .04372|2.649 / .140|-.81 / +9.00|

347 samples span 346 intervals. Metrics use retained 50 Hz prefixes. MuJoCo minimum signed world / heading lateral gap 37.09 / 36.95 mm. Foot-foot contact 0/1797 physics ticks, zero runs. The baseline first contact was at 2.350 s (198/3013 ticks, six runs), beyond this trial. No demonstrated collision improvement.

[Curve](milestones.json) | [Metrics](walk/final.json) | [Verification](walk/verified.json) | [Isaac 50 Hz Fz](walk/isaac_fz.csv) | [Contact audit](audit.json)

Server videos, H.264 800x600 at 50 fps, 90 decoded frames each. SHA256 and paths

~~
e7028173183c74506da34314aa6ebb3bd2d80723520dfe809fcf21529a6c03c6  validation_artifacts/assembly_261110_stage2a_step5/walk/front.mp4
bcf1df2bd8a808924cfd33b4fe021528db259f206be39b845fc3b82bbcdf14e0  validation_artifacts/assembly_261110_stage2a_step5/walk/side.mp4
~~~

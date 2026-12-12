# Gate1A five-seed audit

NOT PASSED. 720 trials, 1 falls. All failed trials retained. Gate1B not started.

|Seed|Command|vx MAE|vy MAE|yaw MAE|Failures|
|---|---|---:|---:|---:|---|
|0|turn_left03|0.005906|0.004139|0.083827|yaw_mae|
|123|turn_left03|0.010953|0.003780|0.125707|yaw_mae|
|2024|right005|0.007980|0.016824|0.053219|vy_mae|
|2024|turn_left03|0.006833|0.003476|0.095586|yaw_mae|
|7|forward005|0.040239|0.003493|0.021181|vx_mae|
|7|forward010|0.058560|0.004202|0.030433|vx_mae|
|7|forward015|0.103769|0.004304|0.029806|vx_mae|
|7|forward020|0.150544|0.004648|0.029595|vx_mae|
|7|turn_left03|0.008854|0.004484|0.093729|yaw_mae|
|7|turn_right03|0.016910|0.003610|0.084487|yaw_mae|

Full 720 trial records: all_trials.json. All 45 command aggregates: audit.json. Seed0 resumed after interruption; no bit-exact continuity claim. Failed partial-duration errors are diagnostic only. Results already fail command means, irrespective of stricter per-trial interpretation. Frozen gates and selected final checkpoints unchanged. Await maintainer decision.

# Issue23 mass_v2: unchanged TBC closed-loop load verification

Recorded 2026-12-08T22:40:24.151273+08:00. Source decision: https://github.com/weiguang52/HUMANOID_TW/issues/23#issuecomment-7520200293

**Six baseline trials survived. Both support sides completed planned single-support phases. Some motor samples clip at0.6 Nm, and commanded0.05 m/s is NOT accurately tracked. This is load/retention evidence, not a formal Gate1 pass. Await maintainer confirmation; 0 PPO and no policy promotion.**

## Exact setup

- Unique branch tw/assembly-261110-rl. Only HUMANOID_TW test scripts/evidence changed. TBC tracked source/config/assets unchanged before/after and all tbc/*.py SHA256 checked.
- Imported TBC commit 05e2b807463316c72b0ca4a4fe7e05afae11e3bf, unchanged NominalWalkingController + Simulation + ServoBank, all new optional upper FFs disabled, upper commands zero (legacy mode).
- Accepted S74x33 MuJoCo model from PR39-era silicone_sole_74x33_20261205; replaced only31 body inertial mass/COM/tensors with the accepted mass_v2 URDF values. Mesh paths resolved absolutely without changing mesh payloads.
- Geometry, collision sizes/poses/masks/friction, sites, joint limits/axes/origins, actuator mapping, damping/friction/armature compiled arrays all match accepted TBC source. Total mass 1.094206302032 kg.
- Independent100-pose FK vs accepted mass_v2 Pinocchio: max 1.136e-07 m / 7.325e-09 rad.
- Same accepted A3 nominal frame0, explicit double support/base_link frame. NominalWalkingController derives COM height from the new mass distribution as its existing code specifies; no gain/IK/planner tuning.
- step_min_lateral=.042 m, S74x33 half=.037/.0165 m, gait SS=.30 s, DS=.10 s, step height15 mm, original fall gate tilt>45deg or IMU height<.15m.
- Legs0.6 Nm, upper0.3 Nm,6.5rad/s,1ms physics/5ms control,10ms command delay,5ms sensor delay, original encoder quantization and sensor noise. Seeds0/42/123.
- A:2s walk(0) in-place stepping. B:20s walk(.05),100-step budget to keep gait running throughout20s (not the earlier41-step16.16s source-window endpoint). Both commands start at t0, no warmup, source replay, or forced root trajectory.
- No TBC source monkeypatch: replace the Simulation instance's controller with the unchanged NominalWalkingController at construction. Observer wrappers only record returned control/torque and true contacts; they never feed truth to the controller or alter outputs.

## Six fixed baseline trials

Stall means abs(actual motor torque)>=99.9% of leg stall cap. Ratios are physics-tick x14-leg-joint samples, not trial failure rates. PWM full duty is reported separately per joint and is not identical to torque clipping.

|Condition/seed|Survived s|Leg peak Nm|Peak/stall %|Stall joint-samples %|Any leg stalled ticks %|Actual mean vx m/s|Complete planned SS|
|---|---:|---:|---:|---:|---:|---:|---:|
|A_seed0_cap0.6|2.000|0.471276|78.546|0.000000|0.000000|-0.010832|3|
|A_seed42_cap0.6|2.000|0.600000|100.000|0.050000|0.700000|-0.015564|3|
|A_seed123_cap0.6|2.000|0.577469|96.245|0.000000|0.000000|-0.013879|3|
|B_seed0_cap0.6|20.000|0.600000|100.000|0.006429|0.090000|0.004528|48|
|B_seed42_cap0.6|20.000|0.600000|100.000|0.006071|0.085000|0.005665|48|
|B_seed123_cap0.6|20.000|0.600000|100.000|0.002857|0.040000|0.005345|48|

Complete planned SS is measured from the controller phase clock across the whole interval; this is not an assertion that both force thresholds switch instantaneously at phase boundaries. Per-phase true single-support fraction (support Fz>20% body weight and swing Fz<20%) and actual minimum sole-vertex height are recorded. These force thresholds are diagnostic, not a newly invented acceptance gate. The commanded swing is15mm; measured peaks must be reported as measured, not rounded up to15mm.

- A_seed0_cap0.6: root z range 0.292431–0.294805 m; complete-SS swing-sole peak 14.949 mm; per-complete-phase physical single-support fraction range 82.33–97.33%.
- A_seed42_cap0.6: root z range 0.291613–0.294805 m; complete-SS swing-sole peak 14.604 mm; per-complete-phase physical single-support fraction range 83.33–97.00%.
- A_seed123_cap0.6: root z range 0.291853–0.294805 m; complete-SS swing-sole peak 14.801 mm; per-complete-phase physical single-support fraction range 77.67–96.33%.
- B_seed0_cap0.6: root z range 0.291032–0.294805 m; complete-SS swing-sole peak 12.906 mm; per-complete-phase physical single-support fraction range 84.00–99.33%.
- B_seed42_cap0.6: root z range 0.290969–0.294805 m; complete-SS swing-sole peak 12.678 mm; per-complete-phase physical single-support fraction range 83.67–98.67%.
- B_seed123_cap0.6: root z range 0.291093–0.294805 m; complete-SS swing-sole peak 12.777 mm; per-complete-phase physical single-support fraction range 82.00–99.33%.

## Every hip/knee/ankle, each trial

All trials survive, so metrics cover the entire requested duration (2000 or20000 physics ticks). No postfall tail is counted. Torque peaks and cap percentages are recomputed from the saved physics traces.

|Trial|Joint|Peak Nm|Peak/stall %|Stall samples %|PWM full-duty samples %|
|---|---|---:|---:|---:|---:|
|A_seed0_cap0.6|left_hip_pitch_joint|0.346726|57.7877|0.000000|2.350000|
|A_seed0_cap0.6|left_hip_roll_joint|0.356808|59.4679|0.000000|0.000000|
|A_seed0_cap0.6|left_hip_yaw_joint|0.064219|10.7032|0.000000|0.000000|
|A_seed0_cap0.6|left_knee_pitch_joint|0.461474|76.9124|0.000000|13.400000|
|A_seed0_cap0.6|left_ankle_yaw_joint|0.068006|11.3344|0.000000|0.000000|
|A_seed0_cap0.6|left_ankle_pitch_joint|0.471276|78.5460|0.000000|0.700000|
|A_seed0_cap0.6|Lfoot_joint|0.315739|52.6231|0.000000|0.000000|
|A_seed0_cap0.6|right_hip_pitch_joint|0.452484|75.4140|0.000000|3.950000|
|A_seed0_cap0.6|right_hip_roll_joint|0.338093|56.3489|0.000000|0.000000|
|A_seed0_cap0.6|right_hip_yaw_joint|0.074640|12.4400|0.000000|0.000000|
|A_seed0_cap0.6|right_knee_pitch_joint|0.428281|71.3801|0.000000|18.000000|
|A_seed0_cap0.6|right_ankle_yaw_joint|0.075021|12.5036|0.000000|0.000000|
|A_seed0_cap0.6|right_ankle_pitch_joint|0.452937|75.4894|0.000000|1.650000|
|A_seed0_cap0.6|Rfoot_joint|0.367054|61.1756|0.000000|0.000000|
|A_seed42_cap0.6|left_hip_pitch_joint|0.512196|85.3660|0.000000|2.250000|
|A_seed42_cap0.6|left_hip_roll_joint|0.353728|58.9546|0.000000|0.000000|
|A_seed42_cap0.6|left_hip_yaw_joint|0.087184|14.5307|0.000000|0.000000|
|A_seed42_cap0.6|left_knee_pitch_joint|0.405258|67.5430|0.000000|13.350000|
|A_seed42_cap0.6|left_ankle_yaw_joint|0.085083|14.1805|0.000000|0.000000|
|A_seed42_cap0.6|left_ankle_pitch_joint|0.600000|100.0000|0.150000|1.250000|
|A_seed42_cap0.6|Lfoot_joint|0.338756|56.4593|0.000000|0.000000|
|A_seed42_cap0.6|right_hip_pitch_joint|0.471838|78.6397|0.000000|4.100000|
|A_seed42_cap0.6|right_hip_roll_joint|0.338758|56.4597|0.000000|0.000000|
|A_seed42_cap0.6|right_hip_yaw_joint|0.074564|12.4274|0.000000|0.000000|
|A_seed42_cap0.6|right_knee_pitch_joint|0.486117|81.0196|0.000000|18.150000|
|A_seed42_cap0.6|right_ankle_yaw_joint|0.074970|12.4950|0.000000|0.000000|
|A_seed42_cap0.6|right_ankle_pitch_joint|0.600000|100.0000|0.550000|2.550000|
|A_seed42_cap0.6|Rfoot_joint|0.430276|71.7127|0.000000|0.000000|
|A_seed123_cap0.6|left_hip_pitch_joint|0.424324|70.7207|0.000000|2.100000|
|A_seed123_cap0.6|left_hip_roll_joint|0.366544|61.0906|0.000000|0.000000|
|A_seed123_cap0.6|left_hip_yaw_joint|0.078578|13.0963|0.000000|0.000000|
|A_seed123_cap0.6|left_knee_pitch_joint|0.424428|70.7380|0.000000|13.300000|
|A_seed123_cap0.6|left_ankle_yaw_joint|0.080413|13.4022|0.000000|0.000000|
|A_seed123_cap0.6|left_ankle_pitch_joint|0.566558|94.4264|0.000000|0.650000|
|A_seed123_cap0.6|Lfoot_joint|0.321253|53.5422|0.000000|0.000000|
|A_seed123_cap0.6|right_hip_pitch_joint|0.495738|82.6230|0.000000|4.250000|
|A_seed123_cap0.6|right_hip_roll_joint|0.342410|57.0683|0.000000|0.000000|
|A_seed123_cap0.6|right_hip_yaw_joint|0.074692|12.4487|0.000000|0.000000|
|A_seed123_cap0.6|right_knee_pitch_joint|0.416277|69.3796|0.000000|17.950000|
|A_seed123_cap0.6|right_ankle_yaw_joint|0.075040|12.5067|0.000000|0.000000|
|A_seed123_cap0.6|right_ankle_pitch_joint|0.577469|96.2448|0.000000|1.850000|
|A_seed123_cap0.6|Rfoot_joint|0.335284|55.8807|0.000000|0.000000|
|B_seed0_cap0.6|left_hip_pitch_joint|0.600000|100.0000|0.005000|7.980000|
|B_seed0_cap0.6|left_hip_roll_joint|0.418036|69.6726|0.000000|0.000000|
|B_seed0_cap0.6|left_hip_yaw_joint|0.093002|15.5003|0.000000|0.000000|
|B_seed0_cap0.6|left_knee_pitch_joint|0.564405|94.0674|0.000000|21.360000|
|B_seed0_cap0.6|left_ankle_yaw_joint|0.098103|16.3505|0.000000|0.000000|
|B_seed0_cap0.6|left_ankle_pitch_joint|0.582252|97.0419|0.000000|2.825000|
|B_seed0_cap0.6|Lfoot_joint|0.249505|41.5842|0.000000|0.000000|
|B_seed0_cap0.6|right_hip_pitch_joint|0.600000|100.0000|0.045000|8.165000|
|B_seed0_cap0.6|right_hip_roll_joint|0.415475|69.2458|0.000000|0.000000|
|B_seed0_cap0.6|right_hip_yaw_joint|0.087455|14.5758|0.000000|0.000000|
|B_seed0_cap0.6|right_knee_pitch_joint|0.565453|94.2421|0.000000|21.105000|
|B_seed0_cap0.6|right_ankle_yaw_joint|0.102854|17.1424|0.000000|0.000000|
|B_seed0_cap0.6|right_ankle_pitch_joint|0.600000|100.0000|0.040000|3.885000|
|B_seed0_cap0.6|Rfoot_joint|0.307352|51.2253|0.000000|0.000000|
|B_seed42_cap0.6|left_hip_pitch_joint|0.600000|100.0000|0.010000|8.005000|
|B_seed42_cap0.6|left_hip_roll_joint|0.416186|69.3644|0.000000|0.000000|
|B_seed42_cap0.6|left_hip_yaw_joint|0.091732|15.2887|0.000000|0.000000|
|B_seed42_cap0.6|left_knee_pitch_joint|0.553015|92.1691|0.000000|21.260000|
|B_seed42_cap0.6|left_ankle_yaw_joint|0.098845|16.4742|0.000000|0.000000|
|B_seed42_cap0.6|left_ankle_pitch_joint|0.564538|94.0896|0.000000|3.030000|
|B_seed42_cap0.6|Lfoot_joint|0.254059|42.3432|0.000000|0.000000|
|B_seed42_cap0.6|right_hip_pitch_joint|0.600000|100.0000|0.035000|8.120000|
|B_seed42_cap0.6|right_hip_roll_joint|0.420884|70.1473|0.000000|0.000000|
|B_seed42_cap0.6|right_hip_yaw_joint|0.089889|14.9816|0.000000|0.000000|
|B_seed42_cap0.6|right_knee_pitch_joint|0.572874|95.4790|0.000000|21.005000|
|B_seed42_cap0.6|right_ankle_yaw_joint|0.104196|17.3660|0.000000|0.000000|
|B_seed42_cap0.6|right_ankle_pitch_joint|0.600000|100.0000|0.040000|3.840000|
|B_seed42_cap0.6|Rfoot_joint|0.288376|48.0626|0.000000|0.000000|
|B_seed123_cap0.6|left_hip_pitch_joint|0.600000|100.0000|0.010000|7.910000|
|B_seed123_cap0.6|left_hip_roll_joint|0.426879|71.1465|0.000000|0.000000|
|B_seed123_cap0.6|left_hip_yaw_joint|0.104835|17.4724|0.000000|0.000000|
|B_seed123_cap0.6|left_knee_pitch_joint|0.564089|94.0148|0.000000|21.430000|
|B_seed123_cap0.6|left_ankle_yaw_joint|0.094607|15.7679|0.000000|0.000000|
|B_seed123_cap0.6|left_ankle_pitch_joint|0.565040|94.1733|0.000000|2.845000|
|B_seed123_cap0.6|Lfoot_joint|0.241258|40.2096|0.000000|0.000000|
|B_seed123_cap0.6|right_hip_pitch_joint|0.600000|100.0000|0.030000|8.055000|
|B_seed123_cap0.6|right_hip_roll_joint|0.414157|69.0262|0.000000|0.000000|
|B_seed123_cap0.6|right_hip_yaw_joint|0.077590|12.9316|0.000000|0.000000|
|B_seed123_cap0.6|right_knee_pitch_joint|0.572957|95.4929|0.000000|21.015000|
|B_seed123_cap0.6|right_ankle_yaw_joint|0.098654|16.4424|0.000000|0.000000|
|B_seed123_cap0.6|right_ankle_pitch_joint|0.581839|96.9732|0.000000|3.690000|
|B_seed123_cap0.6|Rfoot_joint|0.280713|46.7855|0.000000|0.000000|

## Interpretation and authorization boundary

The earlier open-loop15mm reference collapsed; the unmodified feedback TBC system retains posture for all six current trials with the same0.6 Nm cap. This supports closed-loop load feasibility for these conditions, not hardware sufficiency, universal stability or a causal proof of why the earlier reference fell.

Some0.6 Nm clipping is real and disclosed. No trial falls, so the maintainer's condition of clearly stall-caused falls is absent: **do not run0.8/1.0 Nm controls and do not claim an experimentally measured minimum non-saturating torque**.

The20s forward mean vx is only about0.0045–0.0057m/s for0.05m/s requested; drift also exists in in-place stepping. Do not present these as speed tracking success or pass frozen RL Gate1. No controller gain/foot geometry/trajectory repair was made to hide this.

Pending: maintainer review of the load data and confirmation of the formal motor cap. Then, only when explicitly authorized, integrate mass_v2 into the opt-in RL task and prepare axis_decomposed_v5 (seed42,2500updates, only XY product->arithmetic mean, weight3). Formal9x16/5seedGate1 and MuJoCo zero-shot videos remain unexecuted.

## Reproduction

From the remote HUMANOID_TW repo on the data disk:

1. bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_mass_v2/prepare_tbc_load.py
2. bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_mass_v2/run_tbc_load.py
3. bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_mass_v2/report_tbc_load.py

Requires the unchanged adjacent Traditional_Balance_Control checkout at the recorded commit, its recorded accepted S74x33 model and nominal fixture. preflight.json includes all source hashes and full source paths. robot.xml contains absolute mesh dependencies; preserve/resolve these on a different server. No local data copies or datasets were introduced. No new videos are claimed.

Initialization limitation: unmodified TBC standing_pose uses accepted A3 nominal regularization and a model-derived COM target (0.297885m above soles). Actual initial root height is0.294805m, versus0.273839m in the previous open-loop diagnostic. Both feedback and initialization differ: this is NOT a single-factor causal comparison. Full initial qpos is recorded; no pose tuning followed observed results.

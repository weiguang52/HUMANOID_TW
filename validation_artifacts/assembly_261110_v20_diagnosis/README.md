# v20 CPU phase audit

Run v20_phase_diagnosis.py then v20_phase_traces.py with python_cpu.sh from repo root. Retain original evaluation directories and exports. all72 combines 32 archived episodes and 40 new trials, no retries. 67 survived 20 s, 5 tilt failures (6.94%, exceeds <5%, at most 3 allowed). Fixed grid, one policy, diagnostic only. All four paired v20 failures reproduced exactly. See [Isaac comparison](isaac.md) for 16-trial aggregates; turn heading includes intentional rotation, not error.

CSV suffix k_of_8 denotes phase k/8. Each row is a 1 ms integration interval starting at ms, from reset through 2000 ms or termination. Fz is world vertical ground reaction in N, h is minimum oriented sole box corner z in mm (negative means overlap). Base angles in canonical forward frame, chest rotation relative to initial orientation in world axes, extrinsic xyz degrees. Torque replay checked against saved qpos every tick (<1e-8). First dominant support requires Fz difference >1 N for 20 consecutive ticks, dated at onset. All start right at 10 ms. L peak is maximum minimum-corner height over 10-500 ms. Paired columns v19 / v20.

|case|phase|first L ms|next R ms|L peak mm|base roll at 1 s deg|
|---|---|---|---|---|---|
|left005|.25|98/90|290/310|19.52/3.75|-1.50/7.87|
|left005|.375|30/30|233/270|20.22/-0.08|-1.08/24.17|
|turn_left03|.25|91/90|290/310|19.07/3.36|-2.04/7.39|
|turn_left03|.375|30/30|236/290|19.57/-0.09|-1.25/28.27|

hard5 changes only solref time constant .004 to .002 on both soles and floor in memory. No rescues. Early left clearance loss and delayed right reloading precede large lateral tilt. Contact interaction may still contribute. Different training histories (resumed v19 vs continuous v20), no unique causal attribution to yaw weight.

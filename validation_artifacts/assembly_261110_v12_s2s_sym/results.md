## v12_s2s_sym seed42 — dual-engine diagnostic, 2026-12-12

Fresh 2500 updates. Isaac 144/144 survived. MuJoCo completed 2/9 vs v11 5/9 at phase 0.125. Seven tilt failures. All four prior early failures persist. New failures on forward015, right005 and turn_right03. Both survivors undertrack. No five-seed run or promotion.

|Command|Isaac mean vx/vy/wz|Isaac MAE x/y/yaw|Max abs heading deg|MJ v11 → v12 seconds|MJ v12 mean vx/vy/wz|MJ MAE x/y/yaw|MJ heading deg|Leg stall %|
|---|---|---|---:|---|---|---|---:|---:|
|stand|-0.00164/-0.00380/0.01404|0.01062/0.00664/0.23978|27.58|1.716 → 1.382|-0.03811/-0.16867/0.10745|0.04490/0.17440/0.45393|0.60|3.0546|
|forward005|-0.00276/-0.00165/0.01341|0.05278/0.00615/0.25526|26.15|1.434 → 1.527|-0.04583/-0.16019/0.06100|0.09599/0.16576/0.67440|-6.29|2.3248|
|forward010|-0.00448/-0.00125/0.00712|0.10448/0.00578/0.25726|19.12|20.000 → 20.000|-0.00135/-0.00181/-0.05874|0.10135/0.00829/0.15196|-68.98|4.0289|
|forward015|0.05260/-0.00322/-0.00311|0.09741/0.00803/0.65854|11.41|20.000 → 2.892|-0.06755/-0.00071/-0.07692|0.21755/0.02653/0.42306|-21.36|2.5341|
|forward020|0.07816/-0.00384/0.00528|0.12184/0.00999/0.82169|5.16|20.000 → 20.000|0.08048/-0.00580/-0.00098|0.11952/0.01505/0.79501|0.38|0.0714|
|left005|0.00712/0.05230/0.06238|0.01425/0.00658/0.25402|64.20|2.186 → 1.265|-0.02162/-0.14790/0.15953|0.03817/0.20062/0.40474|2.72|4.9351|
|right005|-0.00671/-0.03510/-0.02568|0.01272/0.01515/0.25428|20.94|20.000 → 2.395|-0.01693/0.07811/-0.02844|0.05459/0.13155/0.46824|6.57|4.7211|
|turn_left03|0.00038/-0.00553/0.01470|0.01280/0.00768/0.34142|33.91|1.366 → 1.265|-0.04131/-0.15137/0.06477|0.04645/0.15793/0.50005|-6.23|3.9639|
|turn_right03|-0.00277/-0.00312/0.01264|0.01067/0.00625/0.37052|28.63|20.000 → 1.336|-0.04099/-0.15522/0.07618|0.04732/0.16119/0.54389|-3.97|4.7583|

Units m/s and rad/s. Isaac means across 16 phases. Heading is total change for turns. MuJoCo partial durations include only the first episode through tilt >0.8 rad. Leg clipping uses 1 kHz samples at 99.9% cap. Same checkpoint verified across engines. All 18 H.264 front/side videos passed frame counts. First, middle and end frames reviewed for color, framing and early tilt in [review sheet](mujoco/review.jpg). Single seed and one MuJoCo phase limit inference. Combined changes do not isolate cause. Await maintainer review.

Isaac command-level tracking passes only stand and left005 under the frozen thresholds. All four forward MAEs exceed 0.03, right005 exceeds 0.015, both turns exceed 0.08. Survival alone hides poor tracking. The v11→v12 decline is already evident in Isaac. Investigate learned command response and symmetry/perturbation interactions before attributing it to transfer.

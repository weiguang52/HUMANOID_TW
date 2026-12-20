# Step 2A-2 | Single support failed in both engines

000433 x0.7, seed42 from scratch, 4096 environments, 2000 updates, final checkpoint only. Both deterministic t=0 runs lost balance before the reference peak. No further PPO. Physics, delays, residual policy pipeline and v26 unchanged. Initial observation/action mismatch below 1e-6.

|Engine|Last valid time / 2.92 s|Lower14 / upper16 MAE rad|Chest / base peak degrees|XY excursion mm|Right peak / max absolute error mm|Leg / upper stall %|
|---|---|---|---|---|---|---|
|Isaac|1.32 / 45.21%|.04572 / .02455|44.03 / 43.97|197.08|78.25 / 25.06|.108 / .095|
|MuJoCo|1.44 / 49.32%|.04449 / .02454|38.13 / 45.70|178.45|75.88 / 17.15|0 / 0|

Only retained 50 Hz samples count. Isaac reset on the following step. MuJoCo failed at 1.441 s, sole pair contact 0/1441 physics ticks. Stall sampled at control boundaries. Full reference right sole peak 157.61 mm, errors computed over matched prefixes only. Left clearance <=2 mm and right >10 mm for 15/67 and 21/73 frames respectively. This geometric proxy does not establish load transfer. Server front.mp4 and side.mp4 H.264 800x600 73 frames each. See [final.json](final.json) for hashes and [audit.json](audit.json) for overlap windows, source times and world positions.

## CPU reconstruction

Original joint angles retained with 50 Hz interpolation. Left sole center XY locked for kick, lowest corner of either foot at 0.15 mm, left gap up to 2.84 mm. For 000071 continuous hip/shoulder heading aligned to +Y, 0.2504 leg scale, 2 mm support hysteresis, exact center lock after smoothing. Flight estimated from scaled pelvis rise with ballistic interpolation between ground boundaries. Flight timing is inferred.

|Clip|Penetration / unintended floating frames|Peak rad/s|Min lateral mm|SAT overlap|Raw inverse dynamics leg / upper peak Nm|
|---|---|---|---|---|---|
|433 .70|0 / 0|6.170|66.45|0/147|.082 / .127|
|071 .50|0 / 0|7.159|-11.93|31/659 (4.70%)|.229 / .929|
|071 .45|0 / 0|6.380|-11.87|35/733 (4.77%)|.271 / 1.128|

Seven intentional airborne samples at each travel speed. Exact stance center slip negligible by construction, not a measurement of edge sliding. Soft anchor slip 102/115 mm. Exact locks displaced pelvis from scaled prior by up to 337/334 mm. Raw torques exclude contact reactions. No frame satisfied exact floating-base equilibrium with the tested 2 mm corner contact friction pyramids. This is a reference feasibility warning, not proof of the failure cause. Recommend checking left load transfer and COM against support before more training. Prefer a cleaner walking clip over training 071 unchanged.

Reproduce on fresh outputs with bash scripts/assembly_261110_stage2a/kick.sh and bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage2a/dynamics.py.

~~text
model_final.pt d01e316bd9cdec2b80408a2f4604147f28dad4c285ee71e9c1bc771f205eca6a
policy.pt 4dbe075883d5d0b55d235e7690f27c5688c773272cd1611005ccff8d5249b9b1
front.mp4 b62c2dbeee03f08b6199ebef1805cd846614e56d7f240166f4c592336924c7a6
side.mp4 6ad08d2ae82fe745801dfa9cb1726bd0b5485593065c35cc1d82251890d35f44
~~~

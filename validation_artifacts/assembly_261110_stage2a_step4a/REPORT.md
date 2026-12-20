# Step 2A-4a | 001828 x0.7 failure timing

**Heading and placement errors precede foot contact.** Contact coincides with a worsening tilt, followed by forward collapse and late yaw reversal. A contact impulse cannot explain the initial yaw error. The run also fails to show sustained overspeed before contact. This one-seed observational replay cannot establish that contact was necessary or sufficient for the fall.

CPU only, original seed42 final policy and archived Step 2A-3b trajectories. Verified hashes, all 151 saved MuJoCo poses within 1e-7 and all 198/3013 sole-pair contact ticks. No edits to training, rewards, weights, reference or physics. No further kick runs.

## MuJoCo at 1 kHz

Times identify the end of each integration tick. A contact on tick 2350 belongs to the interval from 2.349 to 2.350 s. Contact flags come from the solver, poses from separate post-step FK. Reference yaw and +Y position are interpolated linearly, signed error is actual minus reference wrapped into ±180°. Positive yaw turns native +Y toward −X.

| Seconds | First event | Evidence |
|---:|---|---|
|0.011|Leg absolute torque ≥0.57 Nm|Six simultaneous axes including left knee pitch (0.600 Nm), at command delay release.|
|0.183|Heading-frame center gap below 33 mm|32.93 mm, no contact.|
|0.733|Absolute heading error >10°|+10.01°, forward lead 18.75 mm.|
|0.899|Forward lead >50 mm|+50.18 mm.|
|1.051|Chest tilt >15°|15.04°, base only 1.21°. This excursion recovered.|
|1.359|Absolute heading error >20°|+20.07°, lead down to 23.19 mm.|
|2.350|Sole contact|+20.82°, lead 16.50 mm, chest/base 3.82°/3.39°.|
|2.517|First contact block ends|+29.65°, chest/base 15.24°/12.33°.|
|2.554|Last contact|+30.38°, lead 8.33 mm, chest/base 17.02°/13.41°.|
|2.666|Base tilt >15°|15.01°, forward lead only 14.38 mm.|
|2.811|Yaw error turns negative after contact|At 2.900 s it reaches −33.36°.|
|3.013|Base exceeds 0.8 rad|45.85°, yaw −59.72°, lead 157.42 mm.|

Six inclusive contact runs in ms: 2350–2517 (168), 2520–2534 (15), 2536–2537 (2), 2539–2541 (3), 2543–2551 (9), 2554 (1). The first contains 84.85% of contact ticks. Minimum signed right-minus-left center projection on world X was 12.65 mm at 1.290 s. On the actual heading's right axis it was 29.38 mm at 0.246 s. Neither minimum was a collision. Center distance alone omits box orientation, longitudinal offset and height.

Yaw was +20.79°, +20.82°, +20.86° at 2349/2350/2351 ms. The lead was 73 mm at 1 s but **−8.77 mm at 2 s**. Only 8.33 mm of the final 157.42 mm surplus was present at last contact. At 2.34 and 2.36 s the left sole alone carried the measured floor load. At 2.56 s the CoM lay 43.10 mm forward of its center, increasing to 71.69 mm at 2.66 s. The right foot also carried some load then, so the left box is not the full support polygon. The final forward displacement includes falling.

## Comparable 50 Hz samples

Signed yaw is mean [min, max] in degrees. Distances in mm. Each travel interval includes both boundary poses. Load and torque use post-step samples. Left share is summed left Fz divided by summed bilateral Fz. Counts are samples with absolute torque ≥0.57 Nm, not the earlier full-stall criterion. Pitch unless marked otherwise.

| Engine and s | +Y actual / ref | Yaw | Min heading gap | Left share | Main high-torque axes |
|---|---:|---:|---:|---:|---|
|Isaac 0–1|209.47 / 155.93|+15.38 [−2.70,26.79]|23.54|72.94%|R ankle 3, L ankle 2|
|MJ 0–1|228.92 / 155.93|+4.90 [−3.12,11.46]|29.53|65.28%|R ankle 6, L ankle 2|
|Isaac 1–2|97.58 / 161.13|+35.40 [24.57,42.13]|36.25|27.10%|R ankle 19, R hip 9|
|MJ 1–2|79.38 / 161.13|+15.96 [7.23,22.72]|33.79|23.97%|R ankle 13, R hip 1|
|Isaac 2–3|91.03 / 183.03|+36.91 [28.60,42.65]|35.91|73.99%|L hip 22|
|MJ 2–3|341.16 / 183.03|+10.86 [−56.47,30.32]|31.76|77.23%|L hip 12, L hip roll 6|
|Isaac 3–3.56|142.85 / 90.87|+20.44 [10.62,38.69]|37.85|32.15%|L hip, L knee and R ankle 2 each|
|MJ 3–3.013 (1 kHz only)|11.00 / 2.95|−58.24 [−59.72,−56.73]|91.48|no later 50 Hz sample|none|

Both engines initially alternate dominant load L→R→L by second. The 2–3 s window contains repeated left-dominant / shared transitions rather than clean sustained transfer. MJ loses both floor loads at 3.00 s. Isaac switches toward right dominance and still falls. Its positive heading bias persists, while MJ reverses late. At 1 kHz MJ right ankle pitch crosses the threshold on 95 and 284 ticks in seconds one and two, then left hip pitch on 207 and left hip roll on 110 ticks in second three. The first torque event alone is not a diagnosis.

## Single-variable proposals for review only

1. First test root rotation coefficient 2 → 4 with everything else fixed. Aim to lower 1–2 s signed yaw bias and peak absolute yaw, delay the first 20° crossing and improve survival. The quaternion term also constrains lean, so monitor support transfer and hip saturation.
2. Separately test separation weight −50 → −100 at unchanged 42 mm against the original baseline. Aim to reduce contact fraction and longest contact run without degrading +Y tracking or increasing hip-roll saturation. A wider stance may obstruct weight transfer. Do not combine the two trials initially.

[Machine-readable segments and event times](audit.json) · [CPU reproduction script](../../scripts/assembly_261110_stage2a/audit_walk.py). Run from repository root with bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage2a/audit_walk.py. The server retains ticks.csv with all 3013 rows. Support codes use L/R above 80%, D for shared and a dash for unloaded. Paused for review.

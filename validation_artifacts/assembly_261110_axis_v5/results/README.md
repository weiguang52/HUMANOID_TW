# v5 completed diagnostic review
2500updates,16949.71s,checkpoint iteration2499 finite. Nine commands x8even phases x20s,72/72 survivors. Not formal5seed/16random-phaseGate.

Forward.20 actual.20342 vs lateral .06405 / clearance .19285m/s. Side+.05/-.05 actual+.04843/-.04522 vs lateral+.04483/-.04109 and clearance+.00107/-.00116. Forward020 lateral cross-talk .00229 vs clearance .02594.

Yaw NOT solved: left/right MAE .17025/.19728 versus lateral .10651/.11956 and clearance .08697/.23805rad/s. Both exceed frozen.08. Left worsens against both, right improves vs clearance but worsens vs lateral. No overall no-regression or acceptance claim.

Mass and training budget also changed; improvements cannot be attributed solely to reward arithmetic. No checkpoint selection or omitted commands. Saturation below uses1kHz actual output,threshold99.9% cap,denominator20000ticks x8episodes x14legjoints; old20ms snapshots are not represented as1kHz evidence.

|Case|Peak leg Nm|Stall joint-samples %|
|---|---:|---:|
|stand|0.600000|0.028170|
|forward005|0.600000|0.013348|
|forward010|0.600000|0.034107|
|forward015|0.600000|0.072143|
|forward020|0.600000|0.081920|
|left005|0.600000|0.107232|
|right005|0.600000|0.013080|
|turn_left03|0.600000|0.020179|
|turn_right03|0.600000|0.031741|

All per-joint ratios and full9-command comparisons are adjacent JSON. Raw traces/checkpoint remain on remote data disk; no local copies. Partial translation success, unresolved yaw: report to issue23 and await next decision. No automatic policy promotion,5seed expansion or MuJoCoGate1B. No video delivery is claimed by this numerical report.

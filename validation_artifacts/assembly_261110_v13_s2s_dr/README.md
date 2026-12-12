# v13_s2s_dr single-seed diagnostic

[Authorization](https://github.com/weiguang52/HUMANOID_TW/issues/23#issuecomment-7645832867). Fresh seed42, 4096 environments, 2500 updates. Compare the fixed final model against v11 seed42 (Isaac 9/9 commands, MuJoCo 5/9 full episodes).

The v11 reward and runner are retained. Symmetry is disabled. Training changes are confined to one domain-randomization bundle. Joint reset offsets are ±0.015 rad and ±0.05 rad/s with actuator limits initialized before first reset. XY pushes are ±0.04 m/s every 4–7 s without angular pulses. Static/dynamic friction ranges are 0.6–1.1 and 0.5–1.0. Internal proportional gain uses the existing per-environment, per-joint uniform draw rescaled to 0.92–1.08. No warm start.

The queue runs the checkpoint audit, Isaac 9 × 16 paired phases (100042), then the original MuJoCo model and ServoBank at phase 0.125 for nine commands, each capped at 20 seconds. It checks 18 front/side encodes before visual review. Preserve early failures and report partial durations separately. Stop after reporting. This experiment cannot isolate individual contributions within the randomization bundle.

Launch once from repository root with bash scripts/assembly_261110_mass_v2/python_cpu.sh scripts/assembly_261110_stage1/run_v13_dual_engine.py. See v13_queue_status under datasets/practice9/assembly261110_stage1_issue23.

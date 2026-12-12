# v11 seed42, .125 CPU follow-up
Run scripts/assembly_261110_stage1/v11_landing.py with python_cpu.sh after the parent probe. Reuses direct nominal and hard recordings. All MJ traces checked against saved qpos (<1e-8 during replay). [Load comparison](landing.md) and [turn traces](turn.md).

- nominal: original reset at 273.839 mm. touch: lower only z by 0.3515 mm (right overlap ~0.74 micrometres), no preload.
- free: default joint target for 500 unconstrained 1 ms servo ticks, then reset policy clock and initialize delay queues from current sensors and default target. Root 272.452 mm, left/right 5.490/5.244 N, max absolute generalized velocity 0.001275 or less (SI). Near-static, not exact equilibrium. Joint changes up to 0.01957 rad confound an impact-only comparison.
- hard: previous in-memory solver variant for entire episode. No formal changes. Survival alone is not tracking. Single seed and phase; no causal identification of solver parameter or reward.
- turn: 20 ms observations, world angular velocity z, canonical RPY, load and torque for last integration tick; Isaac t0 reconstructed, NaN unavailable. Stop at termination (hard 1250 ms, no Isaac interpolation). Joint order printed above each table.

Only closing the gap changes failure times by <=54 ms. Settling rescues forward survival alone. Both MJ variants show identical first five joint names, support opposite Isaac at 600 and 800 ms, growing roll/pitch before sustained heading reversal in hard. Hard contact does not restore turn balance.

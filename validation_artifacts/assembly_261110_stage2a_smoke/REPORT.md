# Issue #24 · Step 2A-1 · 000113 right-hand wave

2026-12-20 CST. Both final-only, deterministic, t=0 rollouts survived the full 285 intervals at 50 Hz. This smoke test covers one stationary reference and one seed. It cannot establish walking, generalization, hardware safety or the contribution of PPO versus reference feedforward.

| Engine | Time / completion | Lower 14 MAE rad | Upper 16 MAE rad | Peak chest / base tilt deg | Max horizontal base displacement mm | Lower / upper stall |
|---|---:|---:|---:|---:|---:|---:|
| Isaac Lab | 5.70 s / 100% | 0.015754 | 0.041086 | 6.725 / 2.210 | 8.678 | 0% / 0% |
| MuJoCo | 5.70 s / 100% | 0.015709 | 0.041138 | 6.555 / 2.486 | 16.408 | 0% / 0% |

MAE includes both endpoints. Lower group uses indices 0–11 and 28–29. Chest tilt uses chest local Z against world Z via aligned FK. Base tilt uses root quaternion. Stall means |torque| >= stall minus 1e-6 Nm sampled at control boundaries (285 samples per joint), so transient saturation between samples remains possible. MuJoCo sole-box pair contacts occurred on 0/5700 physics ticks. MuJoCo drift exceeded Isaac by 7.73 mm.

## Protocol and evidence

- Independent Unitree-TW-Assembly261110-Mimic. Stage 0, v26 sources, physical assets and old entry points unchanged vs c213849. No TBC edits. mass_v2 USD, S74x33, self collisions off in Isaac. AssemblyServo and ServoBank with 0.6/0.3 Nm, 4 deg, 6.5 rad/s, armature 2e-4, command/read delay 10/5 ms.
- 000113 sampled from 0 to 3.98 s at 0.014 source seconds per 20 ms interval, last sample clamped. Peak finite-difference speed 5.681 rad/s. Fixed XY and orientation, constant vertical offset +1.251 mm for 0.15 mm minimum sole corner clearance. All 286 frames checked by FK and batched Isaac reset. No nominal feet_too_near penalty (42 mm, -50). 25 zero-action steps before PPO.
- Actor 221 includes delayed noisy gyro/gravity/joints, applied command, reference q at offsets 0/2/5/10 and fixed reference quaternion/height. Critic 224 uses clean state plus velocity. Residual target around next q, joint limits and frozen servo physics. The locomotion action slew limiter is replaced by reference plus residual. RSI, pose/translation early stops, q/velocity/root/key body tracking, action rate and effort penalties.
- Fresh seed42, 4096 environments, 2000 PPO updates through index 1999. All 2000 timing audit records finite, peak normalized torque 1. Only model_final.pt evaluated. First deployment check caught an applied-command initialization discrepancy before stepping. Initialized command history and applied value from initial encoder pose. New maximum t=0 observation/action differences 4.77e-7 / 2.09e-7. No policy tuning or retraining.
- Server outputs under this directory. Each H.264 800x600 video decoded to 286 frames at 50 fps (5.72 s container includes final pose). Hashes below. No further curriculum started.

~~text
model_final.pt 3fac435d35f9e12cda647546865d3536923c4f6154d2312a84b661ad074cc9b3
policy.pt 06f5b15fed9d4bf266b352537dbf4c804ad8f0e01448371c6de6834c8866cfb1
front.mp4 a9a93b6f521ace13c5a3fcfd44e513c6a93cbac3d1285d6d53bafbc92ee4a62c
side.mp4 028e96d07803dc5f8ba17b640310cefe9f8b177adb4596344659960c263fb945
~~

## Reproduction on a fresh output directory with Stage 0 and v20 XML present

~~bash
export CUDA_VISIBLE_DEVICES=0
A=scripts/assembly_261110_stage2a
O=validation_artifacts/assembly_261110_stage2a_smoke
mkdir -p "$O"
bash scripts/assembly_261110_mass_v2/python_cpu.sh "$A/prepare.py"
bash scripts/assembly_261110_stage1/python.sh "$A/run.py" --headless --mode probe >"$O/check.log" 2>&1
bash "$A/train.sh"
~~

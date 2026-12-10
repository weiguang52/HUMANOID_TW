# v11 completed diagnostic review
2500updates; single seed x8even phases x20s,NOT formal5seed16random-phaseGate.

|Case|v9 vx/vy|v10 vx/vy|v11 vx/vy|v11 XY MAE|yawMAE v9/v10/v11|stall %|
|---|---|---|---|---|---|---|
|stand|-0.001187/0.000454|-0.006841/-0.000870|-0.000286/-0.000246|[0.01147657772526145, 0.0032015357282944024]|0.027529/0.036288/0.023449|0.004554|
|forward005|0.041165/0.000071|0.045790/-0.000347|0.037766/-0.002035|[0.013980440911836922, 0.004296989704016596]|0.032843/0.043512/0.030686|0.014330|
|forward010|0.090443/0.000380|0.095518/0.000274|0.112428/-0.001065|[0.014694997225888073, 0.004488313163165003]|0.045912/0.038873/0.048189|0.073750|
|forward015|0.139073/0.001056|0.128990/0.000057|0.159356/-0.000543|[0.013747830642387271, 0.004795514862053096]|0.048796/0.037389/0.045951|0.077411|
|forward020|0.182862/0.003260|0.155592/-0.000233|0.196636/0.000321|[0.013179541914723814, 0.0051904303836636245]|0.040330/0.037243/0.043262|0.083527|
|left005|0.010465/0.045146|0.018473/0.046815|0.000120/0.052286|[0.007047429506201297, 0.004623604763764888]|0.032341/0.029731/0.033072|0.019911|
|right005|-0.005057/-0.045545|-0.009117/-0.047961|0.001692/-0.039341|[0.013848609873093665, 0.01090794033370912]|0.052147/0.036124/0.049237|0.007366|
|turn_left03|0.012496/-0.004451|-0.005601/-0.002996|-0.000809/-0.002782|[0.007942623517010361, 0.005168087605852634]|0.072492/0.029678/0.065902|0.022589|
|turn_right03|-0.007045/0.001955|0.015072/-0.000439|-0.004249/0.000800|[0.008474433212541044, 0.0032342479389626533]|0.084898/0.044986/0.066268|0.012366|

## Per-trial checks
[
  {
    "env": 0,
    "case": "stand",
    "partial_gate_pass": true
  },
  {
    "env": 1,
    "case": "stand",
    "partial_gate_pass": true
  },
  {
    "env": 2,
    "case": "stand",
    "partial_gate_pass": true
  },
  {
    "env": 3,
    "case": "stand",
    "partial_gate_pass": true
  },
  {
    "env": 4,
    "case": "stand",
    "partial_gate_pass": true
  },
  {
    "env": 5,
    "case": "stand",
    "partial_gate_pass": true
  },
  {
    "env": 6,
    "case": "stand",
    "partial_gate_pass": true
  },
  {
    "env": 7,
    "case": "stand",
    "partial_gate_pass": true
  },
  {
    "env": 8,
    "case": "forward005",
    "partial_gate_pass": true
  },
  {
    "env": 9,
    "case": "forward005",
    "partial_gate_pass": true
  },
  {
    "env": 10,
    "case": "forward005",
    "partial_gate_pass": true
  },
  {
    "env": 11,
    "case": "forward005",
    "partial_gate_pass": true
  },
  {
    "env": 12,
    "case": "forward005",
    "partial_gate_pass": true
  },
  {
    "env": 13,
    "case": "forward005",
    "partial_gate_pass": true
  },
  {
    "env": 14,
    "case": "forward005",
    "partial_gate_pass": true
  },
  {
    "env": 15,
    "case": "forward005",
    "partial_gate_pass": true
  },
  {
    "env": 16,
    "case": "forward010",
    "partial_gate_pass": true
  },
  {
    "env": 17,
    "case": "forward010",
    "partial_gate_pass": true
  },
  {
    "env": 18,
    "case": "forward010",
    "partial_gate_pass": true
  },
  {
    "env": 19,
    "case": "forward010",
    "partial_gate_pass": true
  },
  {
    "env": 20,
    "case": "forward010",
    "partial_gate_pass": true
  },
  {
    "env": 21,
    "case": "forward010",
    "partial_gate_pass": true
  },
  {
    "env": 22,
    "case": "forward010",
    "partial_gate_pass": true
  },
  {
    "env": 23,
    "case": "forward010",
    "partial_gate_pass": true
  },
  {
    "env": 24,
    "case": "forward015",
    "partial_gate_pass": true
  },
  {
    "env": 25,
    "case": "forward015",
    "partial_gate_pass": true
  },
  {
    "env": 26,
    "case": "forward015",
    "partial_gate_pass": true
  },
  {
    "env": 27,
    "case": "forward015",
    "partial_gate_pass": true
  },
  {
    "env": 28,
    "case": "forward015",
    "partial_gate_pass": true
  },
  {
    "env": 29,
    "case": "forward015",
    "partial_gate_pass": true
  },
  {
    "env": 30,
    "case": "forward015",
    "partial_gate_pass": true
  },
  {
    "env": 31,
    "case": "forward015",
    "partial_gate_pass": true
  },
  {
    "env": 32,
    "case": "forward020",
    "partial_gate_pass": true
  },
  {
    "env": 33,
    "case": "forward020",
    "partial_gate_pass": true
  },
  {
    "env": 34,
    "case": "forward020",
    "partial_gate_pass": true
  },
  {
    "env": 35,
    "case": "forward020",
    "partial_gate_pass": true
  },
  {
    "env": 36,
    "case": "forward020",
    "partial_gate_pass": true
  },
  {
    "env": 37,
    "case": "forward020",
    "partial_gate_pass": true
  },
  {
    "env": 38,
    "case": "forward020",
    "partial_gate_pass": true
  },
  {
    "env": 39,
    "case": "forward020",
    "partial_gate_pass": true
  },
  {
    "env": 40,
    "case": "left005",
    "partial_gate_pass": true
  },
  {
    "env": 41,
    "case": "left005",
    "partial_gate_pass": true
  },
  {
    "env": 42,
    "case": "left005",
    "partial_gate_pass": true
  },
  {
    "env": 43,
    "case": "left005",
    "partial_gate_pass": true
  },
  {
    "env": 44,
    "case": "left005",
    "partial_gate_pass": true
  },
  {
    "env": 45,
    "case": "left005",
    "partial_gate_pass": true
  },
  {
    "env": 46,
    "case": "left005",
    "partial_gate_pass": true
  },
  {
    "env": 47,
    "case": "left005",
    "partial_gate_pass": true
  },
  {
    "env": 48,
    "case": "right005",
    "partial_gate_pass": true
  },
  {
    "env": 49,
    "case": "right005",
    "partial_gate_pass": true
  },
  {
    "env": 50,
    "case": "right005",
    "partial_gate_pass": true
  },
  {
    "env": 51,
    "case": "right005",
    "partial_gate_pass": true
  },
  {
    "env": 52,
    "case": "right005",
    "partial_gate_pass": true
  },
  {
    "env": 53,
    "case": "right005",
    "partial_gate_pass": true
  },
  {
    "env": 54,
    "case": "right005",
    "partial_gate_pass": true
  },
  {
    "env": 55,
    "case": "right005",
    "partial_gate_pass": true
  },
  {
    "env": 56,
    "case": "turn_left03",
    "partial_gate_pass": true
  },
  {
    "env": 57,
    "case": "turn_left03",
    "partial_gate_pass": true
  },
  {
    "env": 58,
    "case": "turn_left03",
    "partial_gate_pass": true
  },
  {
    "env": 59,
    "case": "turn_left03",
    "partial_gate_pass": true
  },
  {
    "env": 60,
    "case": "turn_left03",
    "partial_gate_pass": true
  },
  {
    "env": 61,
    "case": "turn_left03",
    "partial_gate_pass": true
  },
  {
    "env": 62,
    "case": "turn_left03",
    "partial_gate_pass": true
  },
  {
    "env": 63,
    "case": "turn_left03",
    "partial_gate_pass": true
  },
  {
    "env": 64,
    "case": "turn_right03",
    "partial_gate_pass": true
  },
  {
    "env": 65,
    "case": "turn_right03",
    "partial_gate_pass": false
  },
  {
    "env": 66,
    "case": "turn_right03",
    "partial_gate_pass": true
  },
  {
    "env": 67,
    "case": "turn_right03",
    "partial_gate_pass": true
  },
  {
    "env": 68,
    "case": "turn_right03",
    "partial_gate_pass": true
  },
  {
    "env": 69,
    "case": "turn_right03",
    "partial_gate_pass": true
  },
  {
    "env": 70,
    "case": "turn_right03",
    "partial_gate_pass": true
  },
  {
    "env": 71,
    "case": "turn_right03",
    "partial_gate_pass": true
  }
]
Partial checks cover survival, speed/crosstalk,stand/straight heading; stand mean yaw_rate requires separate verification, so these are NOT full formal-gate decisions. No checkpoint selection or omitted samples.1kHz torque threshold99.9% cap,14legs x20000ticks x8episodes. Formal5seed/random-phaseGate and MuJoCo remain unexecuted. Raw traces/checkpoint remote only.

Additional audit: {"stand_mean_yaw_rate_by_phase": [-0.004850440192967653, -0.0053000436164438725, -0.003486697096377611, -0.004504730924963951, -0.003917508292943239, -0.0045164222829043865, -0.003763011423870921, -0.0047427029348909855], "stand_yaw_all_pass": true, "right_turn_mae_by_phase": [0.043708473443984985, 0.08464233577251434, 0.07469254732131958, 0.07181990146636963, 0.07997176796197891, 0.05583452060818672, 0.07609406858682632, 0.04338407143950462]}
All stand yaw means pass. One right-turn phase fails.08 despite aggregate.06627; cannot declare all-trial success or automatically advance. Await maintainer decision.

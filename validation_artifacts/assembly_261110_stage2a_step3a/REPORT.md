# Step 2A-3a | CPU only, no policy or reward change

## 000433 x0.7: transfer started, but support was lost

[50 Hz samples](support.csv) cover 0–1.50 s reference, 0–1.32 s Isaac and 0–1.44 s MuJoCo. No extrapolation past failure. Whole-robot mass-weighted subtree CoM in the S74x33 yaw frame, positive right and forward from sole center. Compare against ±16.5 and ±37 mm. Nominal box is optimistic under tilt or edge contact. CoM containment alone is not a dynamic stability criterion.

|Time|Reference lateral / forward mm|Isaac mm|MuJoCo mm|Left Fz share Isaac / MJ|
|---|---|---|---|---|
|0.48|31.1 / -0.4|24.0 / 0.7|24.2 / 0.4|42.7% / 57%|
|0.96|18.1 / 1.3|26.2 / 11.8|16.2 / 15.0|45.6% / 78%|
|1.20|19.5 / 7.5|83.7 / -66.0|37.2 / -34.6|unknown / 100%|
|1.32|21.2 / 14.6|146.1 / -140.2|45.3 / -100.1|unknown / 100%|

Reference lateral projection outside 76/76 samples, including double support when this alone is expected. First right clearance >10 mm at 1.00 s, reference 1.64 mm outside. Both policies first exceed 10 mm at 1.04 s, already 20.29 / 3.60 mm outside. MuJoCo reaches full left load at 0.98 s with CoM 0.7 mm outside and moving right. Subsequent backward loss is substantial too. At 0.96 s reference / Isaac / MJ ankle roll is 0 / -0.037 / -0.029 rad and hip roll -0.011 / +0.024 / +0.019 rad. The policy does deviate. Evidence supports incomplete or mistimed transfer, not proof of reward causality.

CPU ServoBank replay matched all saved MuJoCo qpos (atol 1e-7, rtol 0). Fz from floor contacts at latest physics tick. Isaac play.jsonl retained just two contact-force samples, at steps 24 and 48. The other Fz entries are unavailable, not zero. Saved poses alone cannot recover actual solver impulses. Enable 50 Hz force logging before the next authorized Isaac run.

## Reward inventory and proposed ablation

Track weight 1, sum of exponentials exp(-error/scale): joint position MSE 5/.008, joint velocity MSE 1/4, root 1-dot(quat)^2 2/.012, height squared 1/.0004, horizontal squared norm 1/.0036, mean of five body exponentials 3/.0016 (feet, pelvis, hands, world squared distances). Additional terms: action delta squared sum -0.02, mean squared torque/stall -0.05, signed sole separation shortfall below 0.042 m -50. Terms integrated at 0.02 s.

First test only XY coefficient 1 to 0.25 during transfer. If still constrained, independently test both foot-roll position squared errors at 0.25 of current contribution, same divisor 30. Keep hip, separation, effort and termination intact. World keypoints still constrain translation. Compare load and CoM before liftoff, survival and foot clearance against unchanged seed42.

## Walking shortlist at 0.7x

|ID|peak rad/s|leg / upper Nm|minimum lateral mm|prior mean / max mm|switches|
|---|---|---|---|---|---|
|001828|5.489|.089 / .141|36.20|35.08 / 62.75|6|
|008293|5.539|.103 / .281|34.28|28.31 / 70.80|6|
|005112|5.134|.090 / .195|33.85|42.42 / 79.86|8|

Recommend 001828 at 0.7x for largest lateral and torque margins and smallest peak prior error among these. 347 frames, alternating sole peak gaps 26.6 / 38.1 mm. All three: zero SAT overlap, minimum of both sole clearances 0.15 mm every frame, zero penetration or unexpected float. Stance center slip <1e-6 mm by construction, not a measurement of physical slip. No-contact RNE includes armature. These checks do not establish contact feasibility or walking success.

From 1348 cpp_refresh sources, rank straightness, vertical excursion and heading stability with alternating feet. Re-solve top 60 using pinned 14a9a993 run_selected stream at 90 Hz, Stage 0 native resampling to 50 Hz and zero added rolls. Test 0.7 then increment 0.1 until first rejection. 12 passing clip-rate pairs. Prior error ranked rather than thresholded. Grounded reconstruction assumes no flight based on source screening, not contact labels. For these three peak lower ankle/toe envelope is 34/26/48 mm. Heading and leg scale as Step 2A-2. Source and native startup may differ.

Reproduce from repo root with CUDA_VISIBLE_DEVICES empty, mass_v2/python_cpu.sh, scripts/assembly_261110_stage2a/support.py and shortlist.py (stdout to this directory/list), then run_selected.py --list on that list with build_native38/tw_retarget to this directory/raw, then walk.py. Full candidate JSONL and derived NPZ retained on server. No PPO. Paused for review.

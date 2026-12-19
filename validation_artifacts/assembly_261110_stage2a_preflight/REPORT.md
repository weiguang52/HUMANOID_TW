# Stage 2A-0 | 30-DoF motion feasibility before training

Base a7ed7d07. CPU only, zero PPO updates. No motion edits, simulation rollouts or changes to frozen assets. **Recommend 000113 at 0.7x for pipeline smoke only**, subject to approval. No clip has demonstrated closed-loop feasibility.

## Curriculum and root decisions

Source identities follow HumanML3D official texts by ID and source skeleton kinematics. Archived caption lists are empty. Source and native SHA256 match the Stage 0 contracts. All four 50 Hz exports have exactly fixed XYZ and orientation within 1e-6; native +Y is forward, -X left. Grounding was a single translation. Human path lengths include sampling jitter; hip-axis span is unwrapped and is not integrated travel or absolute heading.

1. **000113, right-hand wave.** Essentially stationary. Retain fixed horizontal pose and heading for the first smoke. 1.10 mm worst penetration, no near-ground pair faster than 0.03 m/s after rounding. Right wrist exceeds no-load speed at 1x. At 0.7x all joints clear that necessary bound. Allow base tracking tolerance and verify loaded balance before claiming dynamic tracking.
2. **000433, low right kick/scuff.** Local weight transfer, not sustained travel. At 0.7x peak 6.12 rad/s leaves little speed margin. Left support sole sinks up to 13.91 mm while right rises 144 mm. Recover support height and anchor the left foot first. Recheck single-support balance.
3. **000672, nearly static flexed pose.** Texts disagree on squat vs seated/braced. Do not assume a chair or hand support. Slow joints but both feet float in 99.6% of frames. Reground before testing; check if bilateral support requires tilt or an external support. No rate reduction fixes this geometry. Hold out pending support decision.
4. **000071, curved stepping/hopping with turn.** Source travels 4.66 m, hip-axis span about 430 deg. Fixed root removes travel and turning. Fast near-ground motion, signed foot crossing and actual oriented-box overlap remain. At 1x both waist pitch and roll exceed 0.3 Nm. At 0.7x speed still exceeds 6.5; 0.45x gives a kinematic ceiling of 6.16 rad/s, not clearance for training. Reject overlapping frames for review; neither a common rigid root transform nor slower playback resolves inter-foot intersection.

**Minimal derived root track.** Preserve source files, frame mapping and all 30 angles/signs. Derive continuous yaw from source hip/shoulder axes, align initial forward to native +Y, map source time to the archived sample index, and use leg-length-scaled pelvis displacement as a soft prior. Detect support with height and velocity hysteresis from source feet; solve smooth planar root translations against fixed stance anchors, blending both feet in double support. Choose vertical translation from lowest support corners with ground nonpenetration; preserve flight using gravity and boundary continuity instead of pinning airborne frames. Flag incompatible anchors, excessive slip and flight timing. Recompute velocities, accelerations, contact and torque checks after reconstruction and retiming. Keep a separate derived track; do not silently clip or rewrite the input.

## Interpretation and reproducibility

Run scripts/assembly_261110_mass_v2/python_cpu.sh validation_artifacts/assembly_261110_stage2a_preflight/audit.py from the checkout with the archived source paths available. It generates tables.md, reproduced below. Model assembly_261110_v20_phase_gate_yaw235/mujoco/robot.xml has identical SHA256 to the v26 seed 0 evaluation XML (c5d4a0f30c8a1b2acea399ee429edbd8ca67852f1bb94d73e71e08e87c61a753), 1.094206 kg. Use the aligned limits: older mass_v2_closedloop alone caps neck roll at 0.52 instead of 0.523599 rad, spuriously flagging 34.54% of 000672 frames. No aligned limit violations. Near limit means within 0.01 rad of either bound. Clipping is the recorded contract fraction, not a claim about internal solver saturation. Both ankle rolls are zero throughout.

Heights use each S74x33 sole's eight box corners. Max discrepancy vs archived minima <0.0002 mm. Below/above use -2/+2 mm, airborne requires both above, penetration either below. Near-ground speed uses consecutive samples within +/-2 mm and sole center XY, a slip proxy without measured force. SAT reports the largest separating projection over box face normals and cross axes per frame, then the minimum over frames; nonpositive indicates touching/overlap. Width alone is not a collision test.

Fixed-root MuJoCo RNE includes gravity, inertia and armature, excludes external forces, damping, friction and contact impulses. Archived velocities scale with rate and their 50 Hz numerical derivatives with rate squared. Peak columns are absolute maxima. Frame failures mean any joint over 6.5 rad/s or 0.6 Nm (legs including foot roll), 0.3 Nm otherwise. These are separate necessary bounds, not simultaneous servo capability.

Additional support screen: assume virtual vertical regrounding per frame without changing derivatives. Candidate corners within 2 mm of the lowest point, diamond friction cone (mu=1), exact six floating-base equations, minimize peak normalized joint torque via linear programming. Percentages are over all frames, first any solution then solution within stall. Restrictive point support and unchanged root acceleration can make this test infeasible even for a plausible motion. Zero feasible frames does not mean zero torque or prove impossibility. No contact compliance, delays or closed-loop recovery modeled. No Stage 2A-1 authorization implied.

## Measurements

|ID|Source frames|50Hz frames|Net/max/path m|Pelvis height range m / hip-axis span deg|Fixed z mm|
|---|---|---|---|---|---|
|000113|80|200|0.01/0.01/0.04|0.00/7.60|297.2|
|000433|41|103|0.07/0.07/0.24|0.02/37.75|301.77|
|000672|199|498|0.02/0.03/0.17|0.01/1.28|247.93|
|000071|132|330|1.31/1.39/4.66|0.26/429.56|294.38|

|ID|Near limit samples %|Near limit frames %|Clipped fraction|Ankle roll L/R rad|Peak speed|Joint|
|---|---|---|---|---|---|---|
|000113|10.817|100.0|0.0|0.00/0.00|8.0437|right_wrist_yaw_joint|
|000433|0.0|0.0|0.0|0.00/0.00|8.7444|right_knee_pitch_joint|
|000672|7.403|93.78|0.0|0.00/0.00|4.96|left_wrist_yaw_joint|
|000071|13.414|100.0|0.0|0.00/0.00|13.6877|left_wrist_yaw_joint|

|ID|Foot|Min height mm min/P5/P50/P95/max|Below/above %|Near-ground pairs|Median/max horizontal m/s|
|---|---|---|---|---|---|
|000113|L|-0.16/0.42/1.04/1.49/1.57|0.00/0.00|199|0.01/0.03|
|000113|R|-1.10/-1.00/-0.21/0.17/0.33|0.00/0.00|199|0.01/0.03|
|000433|L|-13.91/-13.62/-7.17/1.79/2.69|85.44/4.85|9|0.02/0.06|
|000433|R|-6.81/-4.78/0.28/126.71/144.06|14.56/48.54|34|0.01/0.10|
|000672|L|6.66/10.86/12.24/13.53/13.66|0.00/100.00|0|—|
|000672|R|0.00/5.03/6.60/7.64/7.98|0.00/99.60|1|0.08/0.08|
|000071|L|-4.98/-3.45/1.61/15.55/20.09|16.97/45.45|106|0.16/0.79|
|000071|R|-15.67/-5.15/3.49/13.05/17.62|7.27/66.97|67|0.19/1.04|

|ID|Min lateral mm / below 33 mm % / both airborne % / penetration % / FK error mm / SAT margin mm / touching %|
|---|---|
|000113|83.33/0.00/0.00/0.00/0.00/49.62/0.00|
|000433|66.34/0.00/0.00/85.44/0.00/26.88/0.00|
|000672|116.26/0.00/99.60/0.00/0.00/83.04/0.00|
|000071|-11.93/10.91/25.15/24.24/0.00/-4.47/4.85|

|ID|Rate|Peak rad/s|Over speed %|RNE leg/upper Nm|Over torque %|Support feasible / within stall %|
|---|---|---|---|---|---|---|
|000113|1.0|8.0437|2.0|0.00445/0.09667|0.0|22.00/22.00|
|000113|0.7|5.6306|0.0|0.00371/0.08058|0.0|21.00/21.00|
|000433|1.0|8.7444|17.48|0.09611/0.12864|0.0|0.00/0.00|
|000433|0.7|6.1211|0.0|0.08206/0.11834|0.0|0.00/0.00|
|000672|1.0|4.96|0.0|0.06353/0.17174|0.0|0.00/0.00|
|000672|0.7|3.472|0.0|0.06039/0.16597|0.0|0.00/0.00|
|000071|1.0|13.6877|9.39|0.09624/0.36341|0.61|0.00/0.00|
|000071|0.7|9.5814|1.82|0.04732/0.23038|0.0|0.00/0.00|

|ID|Joint|Speed 1x|Speed 0.7x|Margin rad|Torque 1x|Torque 0.7x|
|---|---|---|---|---|---|---|
|000113|left_hip_pitch_joint|0.10444|0.07311|2.77491|0.00369|0.00345|
|000113|left_hip_roll_joint|0.0712|0.04984|0.68771|0.00394|0.00351|
|000113|left_hip_yaw_joint|0.02632|0.01843|1.04281|0.00027|0.00022|
|000113|left_knee_pitch_joint|0.1072|0.07504|0.00032|0.00254|0.0024|
|000113|left_ankle_yaw_joint|0.0|0.0|0.87|0.00021|0.0002|
|000113|left_ankle_pitch_joint|0.63694|0.44586|0.72474|0.00445|0.00304|
|000113|right_hip_pitch_joint|0.10991|0.07694|2.73979|0.00297|0.00238|
|000113|right_hip_roll_joint|0.07987|0.05591|0.68508|0.00426|0.00371|
|000113|right_hip_yaw_joint|0.0244|0.01708|1.04729|0.0003|0.00024|
|000113|right_knee_pitch_joint|0.0|0.0|0.0|0.00119|0.00113|
|000113|right_ankle_yaw_joint|0.01305|0.00913|0.86853|0.00025|0.00021|
|000113|right_ankle_pitch_joint|0.19037|0.13326|0.76908|0.0023|0.00197|
|000113|waist_yaw_joint|0.38757|0.2713|1.52208|0.0083|0.00407|
|000113|waist_pitch_joint|0.171|0.1197|1.3477|0.09667|0.08058|
|000113|waist_roll_joint|0.33795|0.23657|0.45874|0.08414|0.0593|
|000113|left_shoulder_pitch_joint|0.48333|0.33833|0.6366|0.00814|0.00704|
|000113|left_shoulder_roll_joint|0.28685|0.20079|0.25217|0.01181|0.01146|
|000113|left_shoulder_yaw_joint|2.4476|1.71332|0.70581|0.00971|0.00561|
|000113|left_elbow_pitch_joint|1.00291|0.70204|0.32336|0.00893|0.00728|
|000113|left_wrist_yaw_joint|3.24173|2.26921|0.99221|0.02381|0.01171|
|000113|right_shoulder_pitch_joint|3.28982|2.30287|0.63122|0.02605|0.02491|
|000113|right_shoulder_roll_joint|1.71157|1.1981|0.26625|0.02834|0.02208|
|000113|right_shoulder_yaw_joint|6.02762|4.21933|0.44138|0.03|0.02019|
|000113|right_elbow_pitch_joint|5.26372|3.6846|0.19763|0.02393|0.01643|
|000113|right_wrist_yaw_joint|8.04369|5.63059|0.18717|0.03303|0.01616|
|000113|neck_yaw_joint|2.31697|1.62188|0.0|0.01121|0.00554|
|000113|neck_roll_joint|3.25816|2.28071|0.07744|0.07725|0.0664|
|000113|neck_pitch_joint|1.61476|1.13033|0.0|0.02589|0.02321|
|000113|Lfoot_joint|0.0|0.0|0.79|1e-05|1e-05|
|000113|Rfoot_joint|0.0|0.0|0.79|1e-05|1e-05|
|000433|left_hip_pitch_joint|0.85748|0.60024|2.59701|0.00554|0.00526|
|000433|left_hip_roll_joint|0.43881|0.30717|0.68354|0.01229|0.0065|
|000433|left_hip_yaw_joint|0.6199|0.43393|0.90849|0.00223|0.00114|
|000433|left_knee_pitch_joint|1.38746|0.97122|0.06184|0.01012|0.00948|
|000433|left_ankle_yaw_joint|0.0|0.0|0.87|0.00019|0.00014|
|000433|left_ankle_pitch_joint|0.67876|0.47513|0.53331|0.00206|0.0015|
|000433|right_hip_pitch_joint|4.15423|2.90796|1.35032|0.09611|0.08206|
|000433|right_hip_roll_joint|1.38961|0.97273|0.33642|0.03617|0.02162|
|000433|right_hip_yaw_joint|2.59665|1.81765|0.917|0.03503|0.02032|
|000433|right_knee_pitch_joint|8.74439|6.12107|0.08562|0.05091|0.02986|
|000433|right_ankle_yaw_joint|4.66026|3.26218|0.41563|0.02203|0.01064|
|000433|right_ankle_pitch_joint|1.7892|1.25244|0.63259|0.00865|0.00553|
|000433|waist_yaw_joint|0.87785|0.61449|1.21572|0.01627|0.00797|
|000433|waist_pitch_joint|0.71241|0.49869|1.25364|0.10192|0.09509|
|000433|waist_roll_joint|1.00522|0.70365|0.17349|0.12864|0.11834|
|000433|left_shoulder_pitch_joint|2.68591|1.88014|0.41786|0.02698|0.0164|
|000433|left_shoulder_roll_joint|1.56563|1.09594|0.18815|0.02201|0.0143|
|000433|left_shoulder_yaw_joint|4.40869|3.08608|0.34499|0.02012|0.01149|
|000433|left_elbow_pitch_joint|5.32573|3.72801|0.07427|0.0204|0.01634|
|000433|left_wrist_yaw_joint|8.49503|5.94652|0.38816|0.03386|0.01668|
|000433|right_shoulder_pitch_joint|1.12525|0.78768|0.456|0.01022|0.00573|
|000433|right_shoulder_roll_joint|0.51052|0.35736|0.15931|0.01889|0.01785|
|000433|right_shoulder_yaw_joint|4.06776|2.84743|0.22812|0.01138|0.00525|
|000433|right_elbow_pitch_joint|1.38445|0.96911|0.36546|0.01515|0.01014|
|000433|right_wrist_yaw_joint|6.51318|4.55922|0.07451|0.02084|0.01019|
|000433|neck_yaw_joint|1.26817|0.88772|0.01361|0.01277|0.01126|
|000433|neck_roll_joint|0.94678|0.66275|0.16099|0.01956|0.01795|
|000433|neck_pitch_joint|1.56592|1.09614|0.03526|0.0285|0.02575|
|000433|Lfoot_joint|0.0|0.0|0.79|5e-05|2e-05|
|000433|Rfoot_joint|0.0|0.0|0.79|0.00027|0.00012|
|000672|left_hip_pitch_joint|1.00843|0.7059|1.62337|0.06347|0.06039|
|000672|left_hip_roll_joint|0.38127|0.26689|0.51854|0.01058|0.008|
|000672|left_hip_yaw_joint|0.0|0.0|1.05|0.0046|0.00375|
|000672|left_knee_pitch_joint|1.99333|1.39533|0.86874|0.00982|0.00575|
|000672|left_ankle_yaw_joint|0.99431|0.69602|0.6137|0.00315|0.00161|
|000672|left_ankle_pitch_joint|0.16244|0.11371|0.76102|0.0026|0.00215|
|000672|right_hip_pitch_joint|1.90951|1.33666|1.6141|0.06353|0.05821|
|000672|right_hip_roll_joint|0.60768|0.42538|0.47627|0.01384|0.01051|
|000672|right_hip_yaw_joint|0.0|0.0|1.05|0.00564|0.00465|
|000672|right_knee_pitch_joint|3.87779|2.71445|0.71653|0.01827|0.00819|
|000672|right_ankle_yaw_joint|1.63159|1.14211|0.55484|0.00535|0.00251|
|000672|right_ankle_pitch_joint|0.14186|0.0993|0.74655|0.00185|0.00159|
|000672|waist_yaw_joint|0.07359|0.05151|1.48306|0.00319|0.00156|
|000672|waist_pitch_joint|0.46448|0.32513|1.21902|0.17174|0.16597|
|000672|waist_roll_joint|0.12517|0.08762|0.4798|0.07153|0.06573|
|000672|left_shoulder_pitch_joint|1.23397|0.86378|0.68133|0.02446|0.0182|
|000672|left_shoulder_roll_joint|0.1281|0.08967|0.30184|0.00857|0.00721|
|000672|left_shoulder_yaw_joint|1.53776|1.07643|0.57052|0.00981|0.00689|
|000672|left_elbow_pitch_joint|2.37063|1.65944|0.95278|0.0289|0.02073|
|000672|left_wrist_yaw_joint|4.96002|3.47202|0.70829|0.02063|0.01005|
|000672|right_shoulder_pitch_joint|0.61743|0.4322|0.74416|0.0211|0.02034|
|000672|right_shoulder_roll_joint|0.12558|0.08791|0.25298|0.00562|0.00529|
|000672|right_shoulder_yaw_joint|0.57117|0.39982|0.53116|0.00814|0.00648|
|000672|right_elbow_pitch_joint|2.274|1.5918|0.9631|0.02707|0.02012|
|000672|right_wrist_yaw_joint|1.88352|1.31846|0.88632|0.0058|0.00275|
|000672|neck_yaw_joint|2.42214|1.6955|0.0|0.01222|0.00914|
|000672|neck_roll_joint|2.93056|2.05139|0.0|0.08706|0.0751|
|000672|neck_pitch_joint|1.61476|1.13033|0.0|0.03367|0.03143|
|000672|Lfoot_joint|0.0|0.0|0.79|1e-05|1e-05|
|000672|Rfoot_joint|0.0|0.0|0.79|2e-05|1e-05|
|000071|left_hip_pitch_joint|3.13174|2.19222|2.30434|0.07809|0.04332|
|000071|left_hip_roll_joint|1.75328|1.2273|0.48237|0.07893|0.04218|
|000071|left_hip_yaw_joint|0.35429|0.248|1.02761|0.00204|0.00114|
|000071|left_knee_pitch_joint|0.388|0.2716|0.0|0.03668|0.01759|
|000071|left_ankle_yaw_joint|0.50122|0.35085|0.83644|0.00221|0.00122|
|000071|left_ankle_pitch_joint|7.49361|5.24552|0.38618|0.05855|0.02937|
|000071|right_hip_pitch_joint|3.03752|2.12626|2.33599|0.08142|0.04525|
|000071|right_hip_roll_joint|3.83208|2.68245|0.45538|0.09624|0.04732|
|000071|right_hip_yaw_joint|0.26538|0.18577|1.0127|0.00229|0.00112|
|000071|right_knee_pitch_joint|0.40492|0.28344|0.0|0.03573|0.0191|
|000071|right_ankle_yaw_joint|0.0|0.0|0.87|0.00262|0.00118|
|000071|right_ankle_pitch_joint|5.09104|3.56373|0.43224|0.04009|0.01826|
|000071|waist_yaw_joint|1.75034|1.22524|1.33662|0.0848|0.04155|
|000071|waist_pitch_joint|2.63815|1.84671|1.07471|0.34374|0.23038|
|000071|waist_roll_joint|2.28116|1.59681|0.22389|0.36341|0.21287|
|000071|left_shoulder_pitch_joint|4.18948|2.93264|0.22558|0.08468|0.03869|
|000071|left_shoulder_roll_joint|3.41747|2.39223|0.10742|0.03515|0.02543|
|000071|left_shoulder_yaw_joint|11.53044|8.07131|0.0|0.05056|0.02491|
|000071|left_elbow_pitch_joint|11.96411|8.37487|0.0|0.06754|0.03562|
|000071|left_wrist_yaw_joint|13.68768|9.58138|0.15117|0.04891|0.02388|
|000071|right_shoulder_pitch_joint|3.03911|2.12737|0.4076|0.02916|0.0161|
|000071|right_shoulder_roll_joint|1.47978|1.03585|0.20587|0.02469|0.01697|
|000071|right_shoulder_yaw_joint|7.16232|5.01362|7e-05|0.03517|0.01718|
|000071|right_elbow_pitch_joint|3.86042|2.70229|0.0|0.0191|0.01136|
|000071|right_wrist_yaw_joint|7.9567|5.56969|0.05904|0.04147|0.02033|
|000071|neck_yaw_joint|2.51251|1.75876|0.04924|0.04832|0.03079|
|000071|neck_roll_joint|3.64644|2.55251|0.03062|0.17546|0.12015|
|000071|neck_pitch_joint|1.70947|1.19663|0.03944|0.07263|0.06545|
|000071|Lfoot_joint|0.0|0.0|0.79|0.00026|0.00013|
|000071|Rfoot_joint|0.0|0.0|0.79|0.00034|0.00017|

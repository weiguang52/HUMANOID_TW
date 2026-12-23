import json
from pathlib import Path
h=Path("validation_artifacts/assembly_261110_stage2b_step1")
rows=list(map(json.loads,(h/"full.jsonl").read_text().splitlines()))
assert len({r["id"] for r in rows})==len(rows)==60
print("""# Stage 2B-0 | CPU admission blocked

Only three walks pass, all mandatory training examples. With the wave this leaves four training candidates and no independent test. At least four additional training and two unseen walks are required. No split frozen, PPO or evaluation started. Request a larger source pool at unchanged rates and gates.

Sequential counts: 60 original candidates, 20 below 4.5 rad/s, 4 also at or below 0.21 m/s peak native +Y, 3 also inside +/-0.45 rad/s yaw. All three pass SAT and ground checks. The result does not depend on additional legacy filters. Diagnostic files for legacy rejects are not approved training inputs.

Use the original 90 to 50 Hz pipeline and 0.45 time scaling. Native X/Y velocities in m/s, yaw and peak joint speed in rad/s. RNE peaks in Nm include armature and exclude floor reactions. Lowest sole corner must stay in [0,2) mm. Zero SAT overlaps and finite tensors required. Wave uses the original 0.7 stationary reference with speed limit 6.0. A dash indicates early rejection at the 6.5 rad/s servo limit. Values rounded after selection.

|Clip|Role|Rate|Frames / s|Body X|Body Y|Yaw rate|Peak joint|Leg / upper RNE|SAT overlaps|Lowest mm|
|---|---|---|---|---|---|---|---|---|---|---|""")
for r in [json.loads((h/"wave.json").read_text())]+sorted(rows,key=lambda r:not r.get("clean")):
    k=r["id"]
    if "n" not in r:
        print(f'|{k}|reject|0.45|-|-|-|-|{r["speed"]:.4f}|-|-|-|')
        continue
    ranges=["%.4f to %.4f"%(r["lo"][i],r["hi"][i]) for i in (0,1,3)]
    print("|%s|%s|%s|%d / %.2f|%s|%.4f|%.5f / %.5f|%d|%.3f to %.3f|"%(k,"required train" if r["clean"] else "reject",.7 if k=="000113" else .45,r["n"],(r["n"]-1)/50,"|".join(ranges),r["speed"],r["leg"],r["upper"],r["overlap"],r["zmin"],r["zmax"]))

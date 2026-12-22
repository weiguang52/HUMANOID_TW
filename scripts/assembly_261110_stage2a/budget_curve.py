"""Read log snapshots. Termination flags overlap and RSI end is not full playback."""
import json
import math
from pathlib import Path
import re
import sys

log = Path(sys.argv[1]).read_text(errors="replace")
parts = re.split(r"Learning iteration\s+(\d+)/(?:6000|3000|2500)\b", log)
rows = []
for index, block in zip(parts[1::2], parts[2::2]):
    update = int(index) + 1
    if update % 500 or "Iteration time:" not in block:
        continue
    row = {"update": update}
    labels = {"mean_ep_len": "Mean episode length", "mean_reward": "Mean reward",
              "noise_std": "Mean action std"}
    for key in ("time_out", "low", "tilt", "torso_contact", "deviation", "end"):
        labels[key] = "Episode_Termination/" + key
    for key, label in labels.items():
        value = float(re.search(r"^\s*" + label + r":\s*(\S+)", block, re.M)[1])
        assert math.isfinite(value)
        row[key] = value
    row["length_over_539" if "--slow7" in sys.argv else "length_over_347"] = row["mean_ep_len"] / (539 if "--slow7" in sys.argv else 347)
    rows.append(row)
target = len(rows)*500 if "--partial" in sys.argv else 2500 if "--slow7" in sys.argv else (3000 if "--local6" in sys.argv else 6000)
assert [r["update"] for r in rows] == list(range(500, target+1, 500))
print(json.dumps(rows, indent=2))

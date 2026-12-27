"""Read log snapshots. Termination flags overlap and RSI end is not full playback."""
import json
import math
from pathlib import Path
import re
import sys

log = Path(sys.argv[1]).read_text(errors="replace")
parts = re.split(r"Learning iteration\s+(\d+)/(?:5000|3000|2500)\b", log)
rows = []
for index, block in zip(parts[1::2], parts[2::2]):
    update = int(index) + 1
    if update % 500 or "Iteration time:" not in block:
        continue
    row = {"update": update}
    labels = {"mean_ep_len": "Mean episode length", "mean_reward": "Mean reward",
              "noise_std": "Mean action std"}
    for key in ("low", "tilt", "torso_contact", "end", "sole_collision"):
        labels[key] = "Episode_Termination/" + key
    for key, label in labels.items():
        value = float(re.search(r"^\s*" + label + r":\s*(\S+)", block, re.M)[1])
        assert math.isfinite(value)
        row[key] = value
    rows.append(row)
assert [r["update"] for r in rows]==list(range(500,5001,500))
print(json.dumps(rows,indent=2))

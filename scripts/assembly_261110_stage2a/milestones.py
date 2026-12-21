"""Extract training diagnostics only, never select a checkpoint."""
import json
import math
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(errors="replace")
parts = re.split(r"Learning iteration\s+(\d+)/2500", log)
rows = []
for index, block in zip(parts[1::2], parts[2::2]):
    update = int(index) + 1
    if update % 500:
        continue
    row = {"update": update}
    for label in ("Mean reward", "Mean episode length"):
        value = float(re.search(r"^\s*" + label + r":\s*(\S+)", block, re.M)[1])
        assert math.isfinite(value)
        row[label] = value
    rows.append(row)
assert [r["update"] for r in rows] == list(range(500, 2501, 500))
print(json.dumps(rows, indent=2))

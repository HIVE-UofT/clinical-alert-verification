"""Record model and score digests for the replay and Hummingbird experiments."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parent
rows = []
for path in sorted((root / "cache/fitted").glob("*.npz")):
    row = json.loads(path.with_suffix(".json").read_text())
    row["paired_sha256"] = sha256(path.read_bytes()).hexdigest()
    rows.append(row)
assert len(rows) == 360
pd.DataFrame(rows).to_csv(root / "results/fit_hashes.csv", index=False)

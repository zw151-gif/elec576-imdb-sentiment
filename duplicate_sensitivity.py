"""Remove fit/validation exact text matches and retain one test item per text hash."""
import csv
import json
from pathlib import Path

import numpy as np

root = Path("results")
with (root/"split_manifest.csv").open() as f:
    manifest = list(csv.DictReader(f))
seen = {r["clean_text_sha256"] for r in manifest if r["partition"]!="test"}
keep = []
for r in sorted(manifest,key=lambda r:r["source_path"]):
    if r["partition"]=="test" and r["clean_text_sha256"] not in seen:
        seen.add(r["clean_text_sha256"])
        keep.append(r["source_path"].removeprefix("test/"))
scores = {}
for name in ["lstm","tiny","base"]:
    with (root/f"{name}.csv").open() as f:
        rows = {r["id"]:r for r in csv.DictReader(f)}
    scores[name] = np.array([float(rows[k]["positive_probability"]) for k in keep])
    y = np.array([int(rows[k]["label"]) for k in keep])
out = {name:float(np.mean((p>.5)==y)) for name,p in scores.items()}
for entry in json.loads((root/"cascade.json").read_text()):
    if entry["policy"]=="uncertainty":
        route = abs(scores["lstm"]-.5)<=entry["threshold"]
        p = np.where(route,scores["base"],scores["lstm"])
        out[f"gate_{entry['nominal_budget']}"] = float(np.mean((p>.5)==y))
(root/"duplicate_sensitivity.json").write_text(json.dumps(dict(n=len(y),accuracy=out),indent=2))

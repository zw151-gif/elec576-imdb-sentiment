"""Export per-review cascade decisions and verify every reported accuracy."""
import csv
import json
from pathlib import Path

import numpy as np

root = Path("results")
def read(name):
    with (root/f"{name}.csv").open() as f:
        return {r["id"]:r for r in csv.DictReader(f)}

small, big = read("lstm"), read("base")
keys = sorted(small)
y = np.array([int(small[k]["label"]) for k in keys])
a, b = [np.array([int(rows[k]["prediction"]) for k in keys]) for rows in [small,big]]
margin = abs(np.array([float(small[k]["positive_probability"]) for k in keys])-.5)
headers = ["id","label","lstm","base","lstm_margin"]
cols = [keys,y,a,b,margin]
for r in json.loads((root/"cascade.json").read_text()):
    if "threshold" not in r:
        continue
    mask = margin <= r["threshold"]
    if r["policy"]=="random":
        mask[:] = False
        mask[np.random.default_rng(576).choice(len(keys),r["routed"],replace=False)] = True
    pred = np.where(mask,b,a)
    assert mask.sum()==r["routed"] and np.isclose(np.mean(pred==y),r["accuracy"])
    prefix = f"{r['policy']}_{int(100*r['nominal_budget'])}"
    headers.extend([prefix+"_use_bert",prefix+"_prediction"])
    cols.extend([mask.astype(int),pred])
with (root/"routing_predictions.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(zip(*cols))

difference = (np.array(cols[headers.index("uncertainty_50_prediction")])==y).astype(int) - (b==y).astype(int)
draws = np.random.default_rng(576).multinomial(len(y),np.bincount(difference+1,minlength=3)/len(y),size=10000)
summary = dict(additional_correct=int(difference.sum()),delta_points=100*float(difference.mean()),
               ci_points=(np.percentile(draws[:,2]-draws[:,0],[2.5,97.5])*100/len(y)).tolist())
(root/"half_vs_base.json").write_text(json.dumps(summary,indent=2))

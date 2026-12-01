"""Time BERT-Tiny on the same 1,000 IMDb requests as the routing experiment."""
import json
import random
import time
import numpy as np
import torch
from cascade import DATA, RESULTS, predictions, predictor

with torch.inference_mode():
    torch.set_num_threads(4)
    rows = predictions("tiny")
    keys = random.Random(576).sample(sorted(rows),1000)
    texts = [(DATA/"aclImdb/test"/k).read_text() for k in keys]
    score = predictor("tiny",None)
    for k,raw in zip(keys[:20],texts[:20]):
        assert abs(score(raw)-float(rows[k]["positive_probability"])) < 1e-4
    times = []
    for raw in texts:
        start = time.perf_counter_ns()
        score(raw)
        times.append((time.perf_counter_ns()-start)/1e6)
    out = dict(policy="tiny",accuracy=json.loads((RESULTS/"tiny.json").read_text())["accuracy"],
               mean_ms=float(np.mean(times)),p95_ms=float(np.percentile(times,95)),timing_n=len(times))
    (RESULTS/"tiny_latency.json").write_text(json.dumps(out,indent=2))

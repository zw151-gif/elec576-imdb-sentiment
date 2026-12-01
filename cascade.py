"""Evaluate validation-calibrated IMDb routing on CPU using saved experiment.py checkpoints.

From the repository root: python cascade.py
Requires prepared data, results/{lstm,base}.{json,pt,csv}. Run once with four CPU
threads. Test timing includes both tokenizers and conditional execution. Models
are resident in memory. Raw text is already read into memory.
"""
import csv
import html
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

RESULTS = Path("results")
DATA = Path("data")
WORDS = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]")


def clean(raw):
    return re.sub(r"<[^>]+>", " ", html.unescape(raw)).lower()


def training_files():
    fit, validation = [], []
    for label, group in enumerate(["neg", "pos"]):
        items = sorted((DATA / "aclImdb/train" / group).glob("*.txt"))
        if len(items) != 12500:
            raise ValueError("Incomplete training corpus")
        random.Random(576 + label).shuffle(items)
        fit.extend(items[1250:])
        validation.extend(items[:1250])
    return fit, validation


class Recurrent(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 100, padding_idx=0)
        self.rnn = nn.LSTM(100, 48, num_layers=2, dropout=.2, bidirectional=True, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(.2), nn.Linear(96, 2))

    def forward(self, ids):
        hidden, _ = self.rnn(self.embedding(ids))
        mask = ids.ne(0).unsqueeze(-1)
        return self.output((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))


def predictor(name, vocab):
    meta = json.loads((RESULTS / f"{name}.json").read_text())
    width, window = meta["width"], meta["best_window"]
    if name in ("base", "tiny"):
        tokenizer = BertTokenizerFast.from_pretrained(str(DATA / name), model_max_length=1000000)
        with torch.device("meta"):
            model = BertForSequenceClassification(BertConfig.from_pretrained(str(DATA / name)))
    else:
        model = Recurrent(len(vocab) + 2)
    model.load_state_dict(torch.load(RESULTS / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True),assign=True)
    if name in ("base", "tiny"):
        emb = model.bert.embeddings
        emb.position_ids = torch.arange(emb.position_embeddings.num_embeddings).expand((1,-1))
        emb.token_type_ids = torch.zeros_like(emb.position_ids)
    model.eval()

    def predict(raw):
        text = clean(raw)
        if name in ("base", "tiny"):
            tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
            budget = width - 2
        else:
            tokens = [vocab.get(word, 1) for word in WORDS.findall(text)]
            budget = width
        ids = tokens[:budget] if window == "head" else tokens[-budget:]
        if name in ("base", "tiny"):
            ids = [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]
        padded = torch.tensor([ids + [0] * (width - len(ids))])
        logits = model(padded) if name == "lstm" else model(padded, attention_mask=padded.ne(0)).logits
        return logits.softmax(-1)[0, 1].item()
    return predict


def predictions(name):
    with (RESULTS / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    result = {row["id"]: row for row in rows}
    if len(rows) != 25000 or len(result) != len(rows):
        raise ValueError("Incomplete test predictions")
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    fit, valid = training_files()
    counts = Counter()
    for path in fit:
        counts.update(WORDS.findall(clean(path.read_text())))
    vocab = {w: i+2 for i, (w, _) in enumerate(counts.most_common(30000))}
    lstm, base = predictor("lstm", vocab), predictor("base", vocab)
    val_margin = [abs(lstm(p.read_text()) - .5) for p in valid]
    small, large = predictions("lstm"), predictions("base")
    keys = sorted(small)
    if small.keys() != large.keys() or any(small[k]["label"] != large[k]["label"] for k in keys):
        raise ValueError("Unaligned test rows")
    y = np.array([int(small[k]["label"]) for k in keys])
    a, b = [np.array([int(rows[k]["prediction"]) for k in keys]) for rows in (small, large)]
    margins = np.array([abs(float(small[k]["positive_probability"]) - .5) for k in keys])
    sample = random.Random(576).sample(range(len(keys)), 1000)
    texts = [(DATA / "aclImdb/test" / keys[i]).read_text() for i in sample]
    for i, raw in zip(sample[:20], texts[:20]):
        for scorer, rows in [(lstm, small), (base, large)]:
            if abs(scorer(raw) - float(rows[keys[i]]["positive_probability"])) > 1e-4:
                raise ValueError("Checkpoint replay differs from archived predictions")
    print("Validation and replay checks passed", flush=True)
    output = []
    for policy, scorer, predicted in [("lstm", lstm, a), ("base", base, b)]:
        elapsed = []
        for raw in texts:
            start = time.perf_counter_ns()
            scorer(raw)
            elapsed.append((time.perf_counter_ns()-start)/1e6)
        print("Timed", policy, flush=True)
        output.append(dict(policy=policy, accuracy=float(np.mean(predicted==y)),
                           timing_n=len(elapsed), mean_ms=float(np.mean(elapsed)),
                           p95_ms=float(np.percentile(elapsed,95))))

    for budget in [.1, .25, .5]:
        threshold = float(np.quantile(val_margin, budget))
        route = margins <= threshold
        n = int(route.sum())
        for policy in ["uncertainty", "random"]:
            mask = route.copy()
            if policy == "random":
                mask[:] = False
                mask[np.random.default_rng(576).choice(len(keys), n, replace=False)] = True
            pred = np.where(mask, b, a)
            elapsed = []
            for i, raw in zip(sample, texts):
                start = time.perf_counter_ns()
                score = lstm(raw)
                send = abs(score-.5) <= threshold if policy == "uncertainty" else bool(mask[i])
                if send:
                    score = base(raw)
                elapsed.append((time.perf_counter_ns()-start) / 1e6)
            diff = (pred == y).astype(int) - (a == y).astype(int)
            hist = np.bincount(diff+1, minlength=3)/len(diff)
            draws = np.random.default_rng(576).multinomial(len(diff),hist,size=10000)
            interval = np.percentile((draws[:,2]-draws[:,0])/len(diff), [2.5,97.5])
            print("Timed",policy,budget,flush=True)
            output.append(dict(gain_ci=interval.tolist(), corrected=int(sum(diff==1)),
                               lost=int(sum(diff==-1)), policy=policy, nominal_budget=budget, threshold=threshold,
                               routed=n, total=len(keys), accuracy=float(np.mean(pred==y)),
                               macro_f1=float(f1_score(y,pred,average="macro")),
                               timing_n=len(elapsed), mean_ms=float(np.mean(elapsed)),
                               p95_ms=float(np.percentile(elapsed,95))))
    (RESULTS / "cascade.json").write_text(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()


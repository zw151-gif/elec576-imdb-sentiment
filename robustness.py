"""Run controlled sentiment probes and a CPU serving benchmark."""
import argparse
import csv
import html
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from model_lstm import Recurrent, words

TEMPLATES = {
    "Negation": [
        ("I would not recommend this {setting} film to a friend.", "I would recommend this {setting} film to a friend."),
        ("The ending of this {setting} film did not work for me.", "The ending of this {setting} film worked for me."),
        ("I did not enjoy this {setting} film.", "I did enjoy this {setting} film."),
        ("This {setting} film never held my attention.", "This {setting} film held my attention."),
    ],
    "Mixed sentiment": [
        ("Some scenes in this {setting} film were excellent, but overall it was awful.", "Some scenes in this {setting} film were awful, but overall it was excellent."),
        ("I liked the first act of this {setting} film, yet I disliked it as a whole.", "I disliked the first act of this {setting} film, yet I liked it as a whole."),
        ("Despite strong acting, this {setting} film was disappointing.", "Despite weak acting, this {setting} film was satisfying."),
        ("The score was wonderful, but I regret watching this {setting} film.", "The score was terrible, but I am glad I watched this {setting} film."),
    ],
    "Opinion target": [
        ("The previous {setting} film was wonderful. This one was terrible.", "The previous {setting} film was terrible. This one was wonderful."),
        ("I loved the original {setting} film. The remake under review was awful.", "I hated the original {setting} film. The remake under review was superb."),
        ("This {setting} film bored me. The director's other film thrilled me.", "This {setting} film thrilled me. The director's other film bored me."),
        ("The competing {setting} film is excellent. I would skip this one.", "The competing {setting} film is awful. I would watch this one again."),
    ],
    "Irony cues": [
        ("What a masterpiece: this {setting} film made me wish I had stayed home.", "What a masterpiece: this {setting} film made me wish it would never end."),
        ("Just what I wanted, another {setting} film where every scene felt like a chore.", "Just what I wanted, another {setting} film where every scene was a pleasure."),
        ("How generous of this {setting} film to give me two hours to regret buying a ticket.", "How generous of this {setting} film to give me two hours of pure enjoyment."),
        ("Great, a {setting} film so gripping that I checked the time every five minutes.", "Great, a {setting} film so gripping that I forgot to check the time."),
    ],
}
SETTINGS = ["mystery", "romance", "sports", "adventure", "fantasy", "heist", "war", "horror"]

def probes():
    for family, patterns in TEMPLATES.items():
        for pattern, (negative, positive) in enumerate(patterns, start=1):
            for setting in SETTINGS:
                pair_id = f"{family}/{pattern}/{setting}"
                for label, template in enumerate((negative, positive)):
                    yield pair_id, family, label, template.format(setting=setting)

def resident_mib():
    size = int(Path("/proc/self/statm").read_text().split()[1])
    return size * os.sysconf("SC_PAGE_SIZE") / 2**20

def worker(args, name):
    torch.set_num_threads(args.threads)
    stats = json.loads((args.results / f"{name}.json").read_text())
    width = stats["width"]
    window = stats["best_window"]
    checkpoint = args.results / f"{name}.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if name == "lstm":
        vocab = json.loads((args.results / "word_vocab.json").read_text())
        model = Recurrent(torch.zeros_like(state["embedding.weight"]))
    else:
        location = str(args.data / name)
        tokenizer = BertTokenizerFast.from_pretrained(location, model_max_length=1000000)
        model = BertForSequenceClassification(BertConfig.from_pretrained(location, num_labels=2))
    model.load_state_dict(state)
    del state
    model.eval()

    @torch.inference_mode()
    def score(texts):
        cleaned = [re.sub(r"<[^>]+>", " ", html.unescape(t)).lower() for t in texts]
        if name == "lstm":
            tokens = [[vocab.get(w, 1) for w in words.findall(t)] for t in cleaned]
            limit = width
        else:
            tokens = tokenizer(cleaned, add_special_tokens=False, return_attention_mask=False)["input_ids"]
            limit = width - 2
        visible = [seq[:limit] if window == "head" else seq[-limit:] for seq in tokens]
        if name != "lstm":
            visible = [[tokenizer.cls_token_id, *seq, tokenizer.sep_token_id] for seq in visible]
        batch = torch.tensor([seq + [0] * (width - len(seq)) for seq in visible], dtype=torch.long)
        logits = model(batch) if name == "lstm" else model(input_ids=batch, attention_mask=batch.ne(0)).logits
        return logits.softmax(-1)[:, 1].tolist()

    sample = list(probes())
    probs = []
    for start in range(0, len(sample), 24):
        probs.extend(score([row[3] for row in sample[start:start + 24]]))
    with (args.results / f"probe_{name}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["pair_id", "family", "label", "text", "positive_probability", "prediction"])
        for row, probability in zip(sample, probs):
            writer.writerow([*row, probability, int(probability > 0.5)])
    paths = [p for label in ("neg", "pos") for p in sorted((args.data / "aclImdb/test" / label).glob("*.txt"))]
    inputs = [p.read_text() for p in random.Random(576).sample(paths, 288)]
    for _ in range(4):
        score(inputs[:24])
    warmed_rss = resident_mib()
    single_ms = []
    for review in inputs[:96]:
        start = time.perf_counter()
        score([review])
        single_ms.append((time.perf_counter() - start) * 1000)
    throughput = []
    for _ in range(3):
        start = time.perf_counter()
        for chunk in range(0, len(inputs), 24):
            score(inputs[chunk:chunk + 24])
        throughput.append(len(inputs) / (time.perf_counter() - start))
    record = {
        "p50_ms": float(np.median(single_ms)),
        "p95_ms": float(np.quantile(single_ms, .95)),
        "throughput": float(np.median(throughput)),
        "throughput_repetitions": throughput,
        "checkpoint_mib": checkpoint.stat().st_size / 2**20,
        "warm_rss_mib": warmed_rss,
    }
    print(json.dumps(record))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--worker", choices=["lstm", "tiny", "base"])
    args = parser.parse_args()
    if args.worker:
        worker(args, args.worker)
        return
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "Linux CPU")
    output = {"cpu": cpu, "threads": args.threads, "single_n": 96, "batch_n": 288, "batch_size": 24,
              "batch_repetitions": 3, "results": {}}
    for name in ("lstm", "tiny", "base"):
        command = [sys.executable, __file__, "--data", str(args.data), "--results", str(args.results),
                   "--threads", str(args.threads), "--worker", name]
        result = subprocess.check_output(command, text=True, env={**os.environ, "TOKENIZERS_PARALLELISM": "false"})
        record = json.loads(result)
        with (args.results / f"probe_{name}.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        for family in TEMPLATES:
            filtered = [row for row in rows if row["family"] == family]
            pairs = {}
            for row in filtered:
                pairs.setdefault(row["pair_id"], []).append(row["label"] == row["prediction"])
            assert all(len(pair) == 2 for pair in pairs.values())
            record.setdefault("probes", {})[family] = {
                "pair_n": len(pairs), "both_correct": sum(all(pair) for pair in pairs.values()),
                "individual_correct": sum(sum(pair) for pair in pairs.values()),
            }
        output["results"][name] = record
        print(name, record, flush=True)
    (args.results / "robustness.json").write_text(json.dumps(output, indent=2))

if __name__ == "__main__":
    main()

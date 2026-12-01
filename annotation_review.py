"""Add anonymous visible-text windows to packets, or score returned independent labels."""
import csv
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("annotation_packets")
PEOPLE = ["Zelin_Liang","Ruohan_Dong","Yiming_Sun","Zeyuan_Wang"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def windows():
    from tokenizers import BertWordPieceTokenizer
    tokenizer = BertWordPieceTokenizer("data/base/vocab.txt", lowercase=True)
    words = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]")
    for person in PEOPLE:
        path = ROOT / f"{person}.csv"
        rows = read(path)
        for row in rows:
            text = row["review"].lower()
            a = list(words.finditer(text))
            b = tokenizer.encode(text,add_special_tokens=False).offsets
            row["visible_A"] = text[a[-96].start():] if len(a)>=96 else text
            row["visible_B"] = text[b[-94][0]:] if len(b)>=94 else text
            row.setdefault("evidence_in_A","")
            row.setdefault("evidence_in_B","")
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    inst = ROOT/"instructions.txt"
    guidance = (" First record the full-review labels and quote. Then compare the evidence with each "
                "visible window, marking yes, partly, no, or unclear for each. A and B identify text windows.\n")
    if guidance.strip() not in inst.read_text():
        inst.write_text(inst.read_text().strip()+guidance)


def score(folder):
    pairs = defaultdict(list)
    keys = {r["blind_id"]:r for r in read(ROOT/"key.csv")}
    for person in PEOPLE:
        rows = read(folder/f"{person}.csv")
        assigned = {k for k,v in keys.items() if person in (v["reader1"],v["reader2"])}
        if len(rows)!=30 or {r["blind_id"] for r in rows}!=assigned:
            raise ValueError(f"Unexpected assignment for {person}")
        for r in rows:
            pairs[r["blind_id"]].append(r)
    out = {}
    for field, choices in {
        "overall_sentiment":["positive","negative","unclear"],
        "primary_phenomenon":["negation","mixed","target","irony","other","none"],
        "evidence_in_A":["yes","partly","no","unclear"],
        "evidence_in_B":["yes","partly","no","unclear"]}.items():
        values = [[r[field].strip().lower() for r in pair] for pair in pairs.values()]
        if any(v not in choices for v in itertools.chain.from_iterable(values)):
            raise ValueError(f"Missing or invalid answer in {field}")
        # Pairings rotate among four readers. Pool marginals across both positions.
        counts = Counter(itertools.chain.from_iterable(values))
        agreement = sum(x==y for x,y in values)/len(values)
        expected = sum((n/(2*len(values)))**2 for n in counts.values())
        out[field] = {"n":len(values),"raw_agreement":agreement,
                      "fleiss_kappa":(agreement-expected)/(1-expected) if expected<1 else None}
    print(json.dumps(out,indent=2))


if __name__ == "__main__":
    if len(sys.argv)==1:
        windows()
    else:
        score(Path(sys.argv[1]))

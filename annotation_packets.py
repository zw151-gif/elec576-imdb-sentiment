"""Create double-blind annotation packets from the official IMDb test predictions.

Run from the repository root after experiment.py lstm and experiment.py base.
Give each reviewer only their own CSV and the instructions. Keep key.csv private
until all four packets have been returned.
"""
import csv
import html
import itertools
import random
import re
from pathlib import Path

people = ["Zelin_Liang", "Ruohan_Dong", "Yiming_Sun", "Zeyuan_Wang"]
rng = random.Random(576)


def read_predictions(model):
    with Path(f"results/{model}.csv").open() as f:
        rows = list(csv.DictReader(f))
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != 25000 or len(rows) != len(by_id):
        raise ValueError(f"Expected 25,000 unique reviews for {model}")
    return by_id


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    lstm, base = map(read_predictions, ("lstm", "base"))
    if lstm.keys() != base.keys():
        raise ValueError("Mismatched test sets")
    groups = {"lstm_only": [], "base_only": [], "both_wrong": []}
    for key in sorted(lstm):
        a, b = lstm[key], base[key]
        if a["label"] != b["label"]:
            raise ValueError(key)
        correct = a["prediction"] == a["label"], b["prediction"] == b["label"]
        group = {(True, False): "lstm_only", (False, True): "base_only",
                 (False, False): "both_wrong"}.get(correct)
        if group:
            groups[group].append(key)

    pairs = list(itertools.combinations(people, 2))
    assignments = []
    for i, (group, keys) in enumerate(groups.items()):
        for j, key in enumerate(rng.sample(keys, 20)):
            assignments.append((key, group, pairs[(20*i + j) % 6]))
    rng.shuffle(assignments)
    packets = {person: [] for person in people}
    key_rows = []
    for index, (key, group, pair) in enumerate(assignments, 1):
        blind_id = f"R{index:03d}"
        raw = (Path("data/aclImdb/test") / key).read_text()
        review = re.sub(r"<[^>]+>", " ", html.unescape(raw)).strip()
        for person in pair:
            packets[person].append([blind_id, review, "", "", ""])
        key_rows.append([blind_id, key, group, *pair])

    folder = Path("annotation_packets")
    folder.mkdir(exist_ok=False)
    for person, rows in packets.items():
        rng.shuffle(rows)
        write_csv(folder / f"{person}.csv",
                  ["blind_id", "review", "overall_sentiment", "primary_phenomenon", "evidence_quote"], rows)
    write_csv(folder / "key.csv", ["blind_id", "imdb_id", "stratum", "reader1", "reader2"], key_rows)
    (folder / "instructions.txt").write_text(
        "Read independently. Judge the writer's overall opinion of the reviewed film: "
        "positive, negative, or unclear. Select one primary feature that complicates that judgment: "
        "negation (a negative expression changes the claim), mixed (competing opinions about the film), "
        "target (an opinion concerns another work or entity), irony (intended meaning reverses the literal wording), "
        "other, or none. Copy the shortest supporting passage. Do not look up the rating or predictions. "
        "Compare labels only after both judgments have been recorded. Report raw agreement per field "
        "before adjudication. Equal sampling across strata does not estimate population prevalence.\n"
    )


if __name__ == "__main__":
    main()

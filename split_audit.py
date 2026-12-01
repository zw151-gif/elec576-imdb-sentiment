"""Rebuild the seeded split manifest and audit exact normalized-text duplicates."""
import csv
import hashlib
import html
import json
import random
import re
from collections import defaultdict
from pathlib import Path

groups = defaultdict(set)
counts = defaultdict(int)
with Path("results/split_manifest.csv").open("w",newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["source_path","partition","label","clean_text_sha256"])
    for original in ["train","test"]:
        for label, dirname in enumerate(["neg","pos"]):
            files = sorted((Path("data/aclImdb")/original/dirname).glob("*.txt"))
            assert len(files)==12500
            random.Random(576+label).shuffle(files)
            for i, file in enumerate(files):
                split = "test" if original=="test" else "validation" if i<1250 else "fit"
                clean = re.sub(r"<[^>]+>", " ", html.unescape(file.read_text())).lower()
                digest = hashlib.sha256(" ".join(clean.split()).encode()).hexdigest()
                groups[split].add(digest)
                counts[split]+=1
                writer.writerow([f"{original}/{dirname}/{file.name}",split,label,digest])
out = {"rows":dict(counts),"distinct_hashes":{k:len(v) for k,v in groups.items()},
       "shared_text_hashes":{f"{a}_{b}":len(groups[a]&groups[b]) for a,b in
                             [("fit","validation"),("fit","test"),("validation","test")]}}
Path("results/split_audit.json").write_text(json.dumps(out,indent=2))
print(out)

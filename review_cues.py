"""Score exact cue retention in the preselected 60-review stratified sample."""
import csv
from collections import Counter
from pathlib import Path

folder = Path("annotation_packets")
rows = {r["blind_id"]:r for f in folder.glob("*_*.csv") for r in csv.DictReader(f.open())}
key = {r["blind_id"]:r["stratum"] for r in csv.DictReader((folder/"key.csv").open())}
def norm(s):
    return " ".join(s.lower().split())
counts = Counter()
with Path("results/blind_cues.tsv").open() as source, Path("results/review_cues.csv").open("w") as dest:
    writer = csv.writer(dest)
    writer.writerow(["id","stratum","cue_type","quote","fully_in_lstm","fully_in_bert"])
    for i, kind, quote in csv.reader(source, delimiter="\t"):
        row = rows[i]
        assert norm(quote) in norm(row["review"]), (i, quote)
        a,b = [norm(quote) in norm(row[k]) for k in ("visible_A","visible_B")]
        writer.writerow([i,key[i],kind,quote,int(a),int(b)])
        counts[key[i],kind]+=1
        counts[key[i],"A"]+=a
        counts[key[i],"B"]+=b
assert sum(counts[s,k] for s in set(key.values()) for k in ("mixed","target","direct","irony","audience"))==60
for s in sorted(set(key.values())):
    print(s,[counts[s,k] for k in ("mixed","target","direct","irony","audience","A","B")])

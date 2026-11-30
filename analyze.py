"""Summarize matched test-set outcomes and paired bootstrap intervals."""
import argparse
import html
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--data",type=Path,default=Path("data"))
p.add_argument("--results",type=Path,default=Path("results"))
p.add_argument("--models",nargs="+",default=["lstm","tiny"])
a=p.parse_args()
tables={m:pd.read_csv(a.results/f"{m}.csv").set_index("id").sort_index() for m in a.models}
first=tables[a.models[0]]
stats={}
for name,table in tables.items():
    assert first.index.equals(table.index) and first.label.equals(table.label)
    assert len(table)==25000 and table.index.is_unique
text=[re.sub("<[^>]+>"," ", html.unescape((a.data/"aclImdb"/"test"/key).read_text())).lower() for key in first.index]
flags={
    "All reviews": np.ones(len(text),dtype=bool),
    "Under 100 words":np.array([len(t.split())<100 for t in text]),
    "100–299 words":np.array([100<=len(t.split())<300 for t in text]),
    "300+ words":np.array([len(t.split())>=300 for t in text]),
    "Negation cue":np.array([bool(re.search(r"\b(?:not|never|no)\b|n['’]t\b",t)) for t in text]),
    "Contrast cue":np.array([bool(re.search(r"\b(?:but|however|although)\b",t)) for t in text])
}
correct={m:t.prediction.eq(t.label).to_numpy() for m,t in tables.items()}
for group,flag in flags.items():
    stats[group]={"n":int(flag.sum()),**{m:float(v[flag].mean()) for m,v in correct.items()}}
pairs={}
for i,left in enumerate(a.models):
    for right in a.models[i+1:]:
        l,r=correct[left],correct[right]
        counts=[int(v.sum()) for v in [l&r,l&~r,~l&r,~l&~r]]
        draws=np.random.default_rng(576).multinomial(len(l),np.array(counts)/len(l),size=10000)
        diff=(draws[:,2]-draws[:,1])/len(l)
        pairs[left+'_'+right]=dict(both_correct=counts[0],left_only=counts[1],right_only=counts[2],both_wrong=counts[3],delta=float((counts[2]-counts[1])/len(l)),ci=np.quantile(diff,[.025,.975]).tolist())
(a.results/"analysis.json").write_text(json.dumps(dict(groups=stats,pairs=pairs),indent=2))

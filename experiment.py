"""Train a sentiment classifier, select an epoch and text window on validation, then score the official test split."""
import argparse
import csv
import gzip
import html
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from transformers import BertForSequenceClassification, BertTokenizerFast

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", choices=["lstm", "tiny", "base"])
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument("--out", type=Path, default=Path("results"))
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--width", type=int, default=96)
parser.add_argument("--threads", type=int, default=3)
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--device", default="cpu")
args = parser.parse_args()
args.out.mkdir(exist_ok=True, parents=True)
torch.set_num_threads(args.threads)
torch.manual_seed(576)
rng = np.random.default_rng(576)
device = torch.device(args.device)

def load_split(name):
    rows = []
    for label, group in enumerate(["neg", "pos"]):
        files = sorted((args.data / "aclImdb" / name / group).glob("*.txt"))
        assert len(files) == 12500
        random.Random(576 + label).shuffle(files)
        for file in files:
            text = re.sub(r"<[^>]+>", " ", html.unescape(file.read_text())).lower()
            rows.append((f"{group}/{file.name}", text, label))
    return rows

official = load_split("train")
train = official[1250:12500] + official[13750:]
valid = official[:1250] + official[12500:13750]
test = load_split("test")
y = {name:torch.tensor([r[2] for r in rows]) for name,rows in [('train',train),('valid',valid),('test',test)]}
batch_size = args.batch
width = args.width

class Recurrent(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=False, padding_idx=0)
        self.rnn = nn.LSTM(100, 48, num_layers=2, dropout=.2, bidirectional=True, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(.2), nn.Linear(96, 2))

    def forward(self, ids):
        hidden, _ = self.rnn(self.embedding(ids))
        mask = ids.ne(0).unsqueeze(-1)
        return self.output((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))

if args.model == "lstm":
    words = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]")
    counts = Counter()
    for _, text, _ in train:
        counts.update(words.findall(text))
    vocab = {w:i+2 for i,(w,_) in enumerate(counts.most_common(30000))}
    weights = torch.randn(len(vocab)+2,100)*.05
    weights[0].zero_()
    with gzip.open(args.data/"glove.gz", "rt") as src:
        next(src)
        for line in src:
            word, _, values = line.partition(" ")
            if word in vocab:
                weights[vocab[word]] = torch.from_numpy(np.fromstring(values,sep=" ",dtype=np.float32))
    model = Recurrent(weights)
    def tokens(text):
        return [vocab.get(w,1) for w in words.findall(text)]
    lr = .002
else:
    path = args.data/args.model
    tokenizer = BertTokenizerFast.from_pretrained(str(path),model_max_length=1000000)
    model = BertForSequenceClassification.from_pretrained(str(path),num_labels=2)
    lr = .00015 if args.model == "tiny" else .00002

def windows(rows):
    n = len(rows)
    head = np.zeros((n,width), dtype=np.int32)
    tail = np.zeros_like(head)
    lengths = []
    for start in range(0,n,256):
        texts = [r[1] for r in rows[start:start+256]]
        sequences = ([tokens(t) for t in texts] if args.model=="lstm" else
                     tokenizer(texts,add_special_tokens=False,return_attention_mask=False)["input_ids"])
        for offset, seq in enumerate(sequences):
            lengths.append(len(seq))
            budget = width if args.model=="lstm" else width-2
            for target,part in [(head,seq[:budget]),(tail,seq[-budget:])]:
                if args.model!="lstm":
                    part=[tokenizer.cls_token_id]+part+[tokenizer.sep_token_id]
                target[start+offset,:len(part)] = part
    return {'head':torch.from_numpy(head),'tail':torch.from_numpy(tail)}, lengths

x_train,_ = windows(train)
x_val,_ = windows(valid)
model.to(device)
optim = torch.optim.AdamW(model.parameters(),lr=lr)
def logits(ids):
    ids = ids.to(device)
    if args.model=="lstm":
        return model(ids)
    return model(input_ids=ids,attention_mask=ids.ne(0)).logits

@torch.inference_mode()
def predict(features):
    model.eval()
    return torch.cat([logits(b).softmax(-1)[:,1].cpu() for b in features.split(batch_size)]).numpy()

history = []
best_score = -1
checkpoint = args.out/f"{args.model}.pt"
for epoch in range(1,args.epochs+1):
    model.train()
    t0 = time.perf_counter()
    loss_total = 0.
    batches = np.array_split(rng.permutation(len(train)), int(np.ceil(len(train)/batch_size)))
    for step, batch in enumerate(batches, 1):
        optim.zero_grad(set_to_none=True)
        pred = logits(x_train['head'][batch])
        loss = nn.functional.cross_entropy(pred,y['train'][batch].to(device))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        loss_total += loss.item()*len(batch)
        if args.model == "base" and (step == 1 or step % 50 == 0):
            print(f"epoch {epoch} step {step}/{len(batches)} elapsed {time.perf_counter()-t0:.1f}s",flush=True)
    elapsed = time.perf_counter()-t0
    record = dict(epoch=epoch,loss=loss_total/len(train),train_seconds=elapsed)
    for window in ['head','tail']:
        probs=predict(x_val[window])
        score=accuracy_score(y['valid'],probs>.5)
        record[window]=score
        if score>best_score:
            best_score,best_epoch,best_window=score,epoch,window
            torch.save(model.state_dict(),checkpoint)
    history.append(record)
    print(record,flush=True)
model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location=device))
x_test,lengths=windows(test)
probs=predict(x_test[best_window])
target=y['test'].numpy()
pred=(probs>.5).astype(int)
res=dict(model=args.model,train_n=len(train),valid_n=len(valid),test_n=len(test),width=width,
         seed=576,threads=args.threads,device=str(device),batch=batch_size,learning_rate=lr,history=history,
         best_epoch=best_epoch,best_window=best_window,parameters=sum(p.numel() for p in model.parameters()),
         accuracy=accuracy_score(target,pred),macro_f1=f1_score(target,pred,average='macro'),
         confusion=confusion_matrix(target,pred).tolist())
(args.out/f'{args.model}.json').write_text(json.dumps(res,indent=2))
with (args.out/f'{args.model}.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['id','label','prediction','positive_probability','token_count'])
    for (key,_,label),p,pr,length in zip(test,pred,probs,lengths):
        writer.writerow([key,label,p,float(pr),length])
print(res,flush=True)

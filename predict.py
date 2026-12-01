"""Score an English movie review with an exported fitted checkpoint."""
import argparse
import html
import json
import re
from pathlib import Path

import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
from model_lstm import Recurrent, words

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=["lstm","tiny","base"])
    parser.add_argument("text",help="Review text to classify")
    parser.add_argument("--bundle",type=Path,default=Path("trained_models"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    root=args.bundle
    meta=json.loads((root/f"{args.model}.json").read_text())
    text=re.sub(r"<[^>]+>"," ",html.unescape(args.text)).lower()
    width=meta['width']
    state=torch.load(root/f"{args.model}.pt",map_location="cpu",weights_only=True)
    if args.model=="lstm":
        vocab=json.loads((root/"word_vocab.json").read_text())
        seq=[vocab.get(w,1) for w in words.findall(text)]
        budget=width
        model=Recurrent(torch.zeros_like(state["embedding.weight"]))
    else:
        tokenizer=BertTokenizerFast.from_pretrained(str(root/args.model),model_max_length=1000000)
        seq=tokenizer(text,add_special_tokens=False)["input_ids"]
        budget=width-2
        config=BertConfig.from_pretrained(str(root/args.model),num_labels=2)
        model=BertForSequenceClassification(config)
    ids=seq[:budget] if meta['best_window']=='head' else seq[-budget:]
    if args.model!="lstm":
        ids=[tokenizer.cls_token_id]+ids+[tokenizer.sep_token_id]
    tensor=torch.tensor([ids+[0]*(width-len(ids))],dtype=torch.long)
    model.load_state_dict(state);model.eval()
    with torch.inference_mode():
        logits=(model(tensor) if args.model=="lstm" else
                model(input_ids=tensor,attention_mask=tensor.ne(0)).logits)
        score=logits.softmax(dim=-1)[0,1].item()
    print(json.dumps({"label":"positive" if score>.5 else "negative","positive_probability":score}))
if __name__=="__main__":
    main()

"""Download and verify the original corpus, embeddings and BERT checkpoints."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path("data"))
parser.add_argument("--models", nargs="+",choices=["lstm","tiny","base"],default=["lstm","tiny","base"])
args = parser.parse_args()
root = args.data
assets = [
    ("imdb.tgz","https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz","c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe")
]
if "lstm" in args.models:
    assets.append(("glove.gz","https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-100/glove-wiki-gigaword-100.gz","4934d4708bf3d65f28fc984dbbfa18af9cbd2505d166a7258a1a957808559b43"))
models = {"tiny":("prajjwal1/bert-tiny","pytorch_model.bin","dab2c2bddcfb48ea430ef63fd76d46d67d704487844d967256a50dd7d7fd0a66","cf3179684f7c360dd6185962d480e7d426ceb8fe49f5db7b64bdc15dba0b8798"),
          "base":("google-bert/bert-base-uncased","model.safetensors","68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3","7160e1553ad2ca51d8c1cb066be533db31826e12d173824c1bb0cb1a4f187d20")}
for name in args.models:
    if name in models:
        repo,weights,weight_hash,config_hash = models[name]
        for filename,hashval in [(weights,weight_hash),("config.json",config_hash),("vocab.txt","07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3")]:
            assets.append((name+"/"+filename,f"https://huggingface.co/{repo}/resolve/main/{filename}",hashval))
for filename,url,digest in assets:
    path=root/filename
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        tmp=path.with_suffix(path.suffix+".part")
        subprocess.run(["curl","-fLsS","--retry","3",url,"-o",str(tmp)],check=True)
        with tmp.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError(f"Checksum mismatch for {filename}")
        tmp.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError(f"Checksum mismatch for {filename}")
with tarfile.open(root/"imdb.tgz") as archive:
    for item in archive:
        parts=Path(item.name).parts
        if len(parts)==4 and parts[0]=="aclImdb" and parts[1] in {"train","test"} and parts[2] in {"neg","pos"} and item.isfile() and item.name.endswith(".txt"):
            archive.extract(item,root,filter="data")

"""Interleave explicitly supplied UTF-8 samples without scanning project trees."""
from pathlib import Path
import argparse, hashlib, json
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--tokenizer",required=True,type=Path)
p.add_argument("--chunks",type=int,default=128)
p.add_argument("--out",type=Path,default=Path("imatrix/calibration.txt"))
# 25%, 25%, 20%, 15%, 15%
weights={"php":5,"tsx":5,"python":4,"ja":3,"en":3}
for key in weights: p.add_argument("--"+key,type=Path,required=True)
a=p.parse_args()
if a.chunks<1: p.error("Expected positive chunks")
tok=Tokenizer.from_file(str(a.tokenizer))
ids={}
seen=set()
for key,w in weights.items():
    raw=getattr(a,key).read_text(encoding="utf-8-sig")
    digest=hashlib.sha256(raw.encode()).hexdigest()
    if digest in seen: p.error("Repeated sample")
    seen.add(digest)
    ids[key]=tok.encode(raw,add_special_tokens=False).ids
    print(key,len(ids[key]),digest)
rounds=(a.chunks+19)//20+1
for key,w in weights.items():
    if len(ids[key]) < rounds*w*512:
        p.error(f"{key} needs {rounds*w*512} tokens")
pieces=[]
for i in range(rounds):
    for key,w in weights.items():
        n=w*512
        pieces.append(tok.decode(ids[key][i*n:(i+1)*n],skip_special_tokens=False))
text="\n\n".join(pieces)
count=len(tok.encode(text,add_special_tokens=False).ids)
if count<a.chunks*512: p.error("Too few tokens")
with a.out.open("x",encoding="utf8",newline="\n") as f: f.write(text)
print(a.out,count)

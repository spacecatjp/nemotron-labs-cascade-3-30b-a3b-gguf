"""Check recorded b13598 fallback warnings against every actual tensor."""
from collections import Counter
from pathlib import Path
import csv,re,sys
import gguf
log=Path(sys.argv[1])
reader=gguf.GGUFReader('output/Nemotron-Labs-Cascade3-Q4_K_M.gguf')
tensors={t.name:t for t in reader.tensors}
pattern=r"warning: (\S+)\s+- ncols\s+(\d+) not divisible by (\d+) \(required for type\s+(\w+)\) -> falling back to\s+(\w+)"
fallback={}
for name,width,block,requested,actual in re.findall(pattern,log.read_text(encoding="utf8")):
    t=tensors[name]
    assert int(width)==int(t.shape[0]) and int(width)%int(block)
    assert actual.upper()==t.tensor_type.name
    row=(name,int(width),int(block),requested.upper(),actual.upper(),t.n_bytes)
    assert fallback.setdefault(name,row)==row
expert={k:v for k,v in fallback.items() if re.fullmatch(r'blk\.\d+\.ffn_(up|down)_exps\.weight',k)}
print("all tensors",Counter(t.tensor_type.name for t in reader.tensors))
print("fallback",len(fallback),"routed",len(expert))
assert len(expert)==46
for group in ('up','down'):
    print(group,Counter((v[3],v[4]) for k,v in expert.items() if f'ffn_{group}_' in k))
    for dtype in ('Q5_0','Q8_0'):
        print(dtype,sorted(int(k.split('.')[1]) for k,v in expert.items() if f'ffn_{group}_' in k and v[4]==dtype))
dest=Path("benchmarks")/(log.stem+"-fallback.csv")
with dest.open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(["tensor","columns","block","requested","stored","bytes","routed_expert"])
    for k,v in fallback.items():w.writerow([*v,int(k in expert)])

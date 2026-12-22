import csv,sys
from eg_gguf import *
load_native(sys.argv[1])
ranking=list(csv.DictReader(open('benchmarks/e-study/ranking.csv')))
assert len(ranking)==46
selected={v['tensor'] for v in ranking[:23]}
base=gguf.GGUFReader('output/Nemotron-Labs-Cascade3-IQ4_NL-Experts-Q8_0.gguf')
bf={t.name:t for t in gguf.GGUFReader('output/Nemotron-Labs-Cascade3-BF16.gguf').tensors}
low={t.name:t for t in gguf.GGUFReader('output/Nemotron-Labs-Cascade3-Q3C-Experts-Q8_0.gguf').tensors}
items=[]
for t in base.tensors:
    if t.name not in selected:items.append(entry(t))
    elif low[t.name].tensor_type.name=='Q2_0':items.append(entry(low[t.name]))
    else:items.append(q2(bf[t.name]))
assert sum(e[2].name=='Q2_0' for e in items)==23
target=Path('output/Nemotron-Labs-Cascade3-E-Experts-Q8_0.gguf')
tmp=target.with_suffix('.partial')
write(tmp,metadata(base),items)
tmp.rename(target)
print(target,target.stat().st_size)

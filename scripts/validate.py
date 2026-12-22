import sys, re, os
from collections import Counter
import gguf
path, kind = sys.argv[1:]
r = gguf.GGUFReader(path)
types = {t.name:t.tensor_type.name for t in r.tensors}
counts = Counter(types.values())
print(path, os.path.getsize(path), counts)
if kind == "matrix":
    import numpy as np
    chunks = r.get_field("imatrix.chunk_count").contents()
    size = r.get_field("imatrix.chunk_size").contents()
    print("chunks", chunks, "size", size, "source", r.get_field("imatrix.datasets").contents())
    data = {t.name:t.data for t in r.tensors}
    observed = []
    for k,values in data.items():
        match = re.fullmatch(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight\.in_sum2", k)
        if not match: continue
        n = data[k.removesuffix(".in_sum2")+".counts"].reshape(-1)
        width = 2688 if match[2]=="up" else 1856
        if n.size!=128 or values.size!=128*width or not np.all(np.isfinite(n) & (n>0)):
            raise ValueError(f"Invalid coverage: {k}")
        if not np.all(np.isfinite(values) & (values>=0)) or not np.all(values.reshape(128,width).sum(1)>0):
            raise ValueError(f"Invalid activation sums: {k}")
        observed.append(n)
    if len(observed)!=46 or chunks<1 or size!=512:
        raise ValueError("Unexpected calibration layout")
    print("Expert matrices",len(observed),"min/max observations",np.min(observed),np.max(observed),
          "per matrix totals",np.unique(np.sum(observed,axis=1)))
    sys.exit()
experts = [v for k,v in types.items() if re.fullmatch(r"blk\.\d+\.ffn_(up|down)_exps\.weight",k)]
if (len(types)!=401 or len(r.tensors)!=401 or len(experts)!=46
        or r.get_field("tokenizer.chat_template") is None
        or r.get_field("general.architecture").contents()!="nemotron_h_moe"):
    raise ValueError("Unexpected Cascade3 layout or missing template")
if kind in ("Q4_0","Q5_0","IQ4_NL"):
    if counts != {kind:46,"Q8_0":118,"F32":237} or set(experts)!={kind}:
        raise ValueError("Unexpected mixed precision")
elif kind in ("BF16","Q8_0"):
    if set(experts)!={kind} or counts!={kind:164,"F32":237}:
        raise ValueError("Unexpected precision")
elif kind in ("Q3A","Q3B","Q3C"):
    extra={"Q3A":set(),"Q3B":{22,24,27,29,31},"Q3C":{17,20,22,24,27,29,31,34}}[kind]
    if counts!={"Q2_0":23+len(extra),"IQ4_NL":23-len(extra),"Q8_0":118,"F32":237}:
        raise ValueError("Incorrect Q3-equivalent split")
    for key,value in types.items():
        m=re.fullmatch(r"blk\.(\d+)\.ffn_(up|down)_exps\.weight",key)
        if m and value!=("Q2_0" if m[2]=="up" or int(m[1]) in extra else "IQ4_NL"):
            raise ValueError(key)
    if r.get_field("quantize.imatrix.chunks_count").contents()!=128:
        raise ValueError("Unexpected importance matrix")
elif kind=="Q4_K_M":
    if "Q4_K" not in counts: raise ValueError("No Q4_K")
else: raise ValueError(kind)

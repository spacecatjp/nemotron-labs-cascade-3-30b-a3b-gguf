import os, struct,ctypes as ct
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import gguf

def string(s):
    b=s.encode()
    return struct.pack("<Q",len(b))+b
def kv(name,form,v):
    return string(name)+struct.pack("<I"+form,dict(H=2,i=5,I=4)[form],v)
def metadata(r,edits={}):
    n=0; result=[]
    fields=[v for k,v in r.fields.items() if not k.startswith("GGUF.")]
    for x,end in zip(fields,[f.offset for f in fields[1:]]+[r.tensors[0].field.offset]):
        if x.name in edits or x.name.startswith("split."):continue
        result.append(r.data[x.offset:end].tobytes())
        n+=1
    for k,v in edits.items():result.append(kv(k,"I",v));n+=1
    return n,b"".join(result)
def write(path,meta,items,idx=None,parts=47,total=401):
    n,header=meta
    if idx is not None:
        header+=kv("split.no","H",idx)+kv("split.count","H",parts)+kv("split.tensors.count","i",total);n+=3
    offset=0
    with path.open("xb") as f:
        f.write(struct.pack("<4sIQQ",b"GGUF",3,len(items),n));f.write(header)
        for name,shape,dtype,data in items:
            f.write(string(name)+struct.pack("<I"+"Q"*len(shape)+"IQ",len(shape),*shape,int(dtype),offset))
            offset+=(data.nbytes+31)//32*32
        f.write(bytes(-f.tell()%32))
        for name,shape,dtype,data in items:
            assert data.flags.c_contiguous
            f.write(memoryview(data).cast("B"))
            f.write(bytes(-f.tell()%32))
def entry(t):return (t.name,tuple(map(int,t.shape)),t.tensor_type,t.data)
def load_native(binpath):
    global lib,q
    lib=ct.CDLL(str(Path(binpath).resolve()/"ggml-base.dll"))
    q=lib.ggml_quantize_chunk
    q.restype=ct.c_size_t
    q.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int64,ct.c_int64,ct.c_int64,ct.c_void_p]
    lib.ggml_quantize_init.argtypes=[ct.c_int]
    lib.ggml_quantize_init.restype=None
def q2(t):
    assert t.tensor_type.name=="BF16"
    width=int(t.shape[0])
    src=t.data.view(np.uint16).reshape(-1,width)
    dst=np.empty((len(src),width//64*18),np.uint8)
    typ=gguf.GGMLQuantizationType.Q2_0
    lib.ggml_quantize_init(int(typ))
    def run(i):
        a=src[i:i+2048]
        x=(a.astype(np.uint32)<<16).view(np.float32)
        assert q(int(typ),x.ctypes.data,dst[i:].ctypes.data,0,len(a),width,None)==dst[i:i+2048].nbytes
    with ThreadPoolExecutor(8) as pool:list(pool.map(run,range(0,len(src),2048)))
    return t.name,tuple(map(int,t.shape))+(1,),typ,dst


import sys,time
import eg_gguf as eg
from eg_gguf import *
load_native(sys.argv[1])
gpu='--gpu' in sys.argv
Q=gguf.GGMLQuantizationType
cache=Path('benchmarks/g-study')
cache.mkdir(exist_ok=True)
r=gguf.GGUFReader('output/Nemotron-Labs-Cascade3-BF16.gguf')
mat={t.name:t.data for t in gguf.GGUFReader('imatrix/imatrix.gguf').tensors}
def quant(x,y,typ,w=None):
    assert x.flags.c_contiguous and y.flags.c_contiguous
    size=eg.q(int(typ),x.ctypes.data,y.ctypes.data,0,len(x),x.shape[1],w.ctypes.data if w is not None else None)
    if size!=y.nbytes:raise ValueError(size)
def convert(t,typ):
    width,rows=map(int,t.shape[:2])
    count=int(np.prod(t.shape[2:]))
    a=t.data.view(np.uint16).reshape(count,rows,width)
    assert t.tensor_type==Q.BF16
    block,sz=gguf.GGML_QUANT_SIZES[typ]
    alignment=256 if count==128 else block
    W,R=(width+alignment-1)//alignment*alignment,rows
    if count==128:R=(rows+255)//256*256
    assert count==128 or W==width
    shape=(W,R,*map(int,t.shape[2:]))
    file=cache/(t.name+'.'+typ.name+'.npy')
    dims=(count,R,W//block*sz)
    if not file.exists():
        tmp=file.with_suffix('.part.npy')
        out=np.lib.format.open_memmap(tmp,mode="w+",dtype=np.uint8,shape=dims)
        w=None
        if t.name+'.in_sum2' in mat:
            sums=mat[t.name+'.in_sum2'].reshape(count,width)
            counts=mat[t.name+'.counts'].reshape(count,1)
            assert np.all(counts>0)
            w=np.zeros((count,W),np.float32)
            w[:,:width]=sums/counts
            assert np.isfinite(w).all()
        assert count==1 or w is not None
        eg.lib.ggml_quantize_init(int(typ))
        def run(pair):
            i,j=pair
            src=a[i,j:j+1024]
            x=np.zeros((len(src),W),np.float32)
            x[:,:width]=(src.astype(np.uint32)<<16).view(np.float32)
            quant(x,out[i,j:j+len(src)],typ,None if w is None else w[i])
        with ThreadPoolExecutor(11) as pool:list(pool.map(run,[(i,j) for i in range(count) for j in range(0,rows,1024)]))
        out[:,rows:]=0
        del out
        tmp.rename(file)
    data=np.load(file,mmap_mode='r')
    assert data.shape==dims
    return t.name,shape,typ,data
def diag(rows,width):
    x=np.eye(rows,width,dtype=np.float32)
    y=np.empty((rows,width//32*18),np.uint8)
    quant(x,y,Q.Q4_0)
    assert np.array_equal(gguf.dequantize(y,Q.Q4_0),x)
    return y
if '--g3-cache' in sys.argv or '--g4-cache' in sys.argv:
    import csv
    ranking=list(csv.DictReader(open('benchmarks/e-study/ranking.csv')))[::-1]
    assert len(ranking)==46
    cache=Path('benchmarks/g3-study')
    cache.mkdir(exist_ok=True)
    byname={t.name:t for t in r.tensors}
    for typ,n in ([(Q.IQ3_S,46)] if '--g4-cache' in sys.argv else [(Q.IQ4_NL,4),(Q.IQ3_S,15)]):
        for row in ranking[:n]:
            start=time.time()
            name=row['tensor']
            _,shape,_,data=convert(byname[name],typ)
            assert shape in [(2816,2048,128),(2048,2816,128)]
            assert not data[:,int(byname[name].shape[1]):].any()
            print(name,typ.name,round(time.time()-start,2),flush=True)
    sys.exit(0)
items=[]
d=diag(2816,2688)
u=diag(2688,2816)
for t in sorted(r.tensors,key=lambda t:'_exps.' not in t.name):
    start=time.time()
    if '_exps.' in t.name:
        items.append(convert(t,Q.IQ3_XXS))
        if '_up_' in t.name:
            prefix=t.name.split('ffn_')[0]
            items.extend([(prefix+'ffn_latent_down.weight',(2688,2816),Q.Q4_0,d),(prefix+'ffn_latent_up.weight',(2816,2688),Q.Q4_0,u)])
    elif t.tensor_type==Q.BF16:
        items.append(convert(t,Q.Q5_0 if gpu and t.name=='token_embd.weight' else Q.IQ4_NL))
    else:
        assert t.tensor_type==Q.F32
        items.append(entry(t))
    print(t.name,round(time.time()-start,2),flush=True)
assert len(items)==447
meta=metadata(r,{'general.file_type':23,'general.quantization_version':2,'nemotron_h_moe.moe_latent_size':2816,'nemotron_h_moe.expert_feed_forward_length':2048})
target=Path('output/Nemotron-Labs-Cascade3-G-IQ3_XXS-IQ4_NL.gguf')
if gpu:target=Path('output/Nemotron-Labs-Cascade3-G2-IQ3_XXS-IQ4_NL-EmbQ5_0.gguf')
tmp=target.with_suffix('.partial')
write(tmp,meta,items)
check=gguf.GGUFReader(str(tmp))
assert sum(t.tensor_type==Q.IQ3_XXS for t in check.tensors)==46
del check
import gc
gc.collect()
tmp.rename(target)
print(target,target.stat().st_size)

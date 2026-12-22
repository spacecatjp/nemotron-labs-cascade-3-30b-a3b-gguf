import csv,re,sys,time,subprocess,tempfile,json,gc
from eg_gguf import *
folder=Path('benchmarks/g3-study')
base=gguf.GGUFReader('output/Nemotron-Labs-Cascade3-G2-IQ3_XXS-IQ4_NL-EmbQ5_0.gguf')
rank=[x['tensor'] for x in csv.DictReader(open('benchmarks/e-study/ranking.csv'))][::-1]
T={t.name:t for t in base.tensors}
assert len(T)==447 and len(rank)==46
def config(n4,n3):
    return {name:'IQ4_NL' if i<n4 else 'IQ3_S' for i,name in enumerate(rank[:n4+n3])}
def item(name,typ):
    t=T[name]
    if typ is None:return entry(t)
    f=folder/(name+'.'+typ+'.npy')
    deadline=time.monotonic()+600
    while not f.exists():
        if time.monotonic()>deadline:raise RuntimeError(str(f))
        time.sleep(2)
    a=np.load(f,mmap_mode='r')
    q=gguf.GGMLQuantizationType[typ]
    block,size=gguf.GGML_QUANT_SIZES[q]
    assert a.nbytes==int(t.n_elements)//block*size
    return name,entry(t)[1],q,a
def compare(path,key):
    log=folder/(key+'.log')
    with log.open('wb') as f:
        subprocess.run([sys.argv[1],'-m',path,'-c','512','-b','512','--chunks','8','-ngl','99','-fa','on','--n-cpu-moe','0','--kl-divergence-base',folder/'writer.kld','--kl-divergence'],stdout=f,stderr=f,check=True)
    txt=log.read_text(encoding='utf8',errors='replace')
    def num(regex):return float(re.findall(regex,txt)[-1])
    return dict(kl=num(r'Mean +KLD:\s*([\d.]+)'),se=num(r'Mean +KLD:\s*[\d.]+\s*±\s*([\d.]+)'),top=num(r'Same top p:\s*([\d.]+)'))
def screen():
    configs=[(0,0),(4,0),(3,3),(2,6),(1,10),(0,12),(0,14),(0,15),(1,11),(2,7),(3,4)]
    extra='--extra' in sys.argv
    if extra:configs=[(0,i) for i in (1,2,3,4,6,8,10,11,13)]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path=lambda i:Path(tmp)/f'candidate-{i:05d}-of-00016.gguf'
        write(path(1),metadata(base),[entry(t) for t in base.tensors if t.name not in rank[:15]],0,16,447)
        prev={}
        with (folder/('extra.csv' if extra else 'screen.csv')).open('w',newline='') as out:
            w=csv.writer(out);w.writerow(['n4','n3','extra_MiB','KL','SE','top_pct'])
            for a,b in configs:
                cfg=config(a,b)
                for i,name in enumerate(rank[:15],2):
                    typ=cfg.get(name)
                    if name in prev and prev[name]==typ:continue
                    value=item(name,typ)
                    path(i).unlink(missing_ok=True)
                    write(path(i),(0,b''),[value],i-1,16,447)
                    prev[name]=typ
                assert (folder/'writer.kld').stat().st_size>5e8
                data=compare(path(1),f'q4-{a}-s-{b}')
                row=[a,b,a*126.5+b*33,*data.values()]
                print(row,flush=True);w.writerow(row);out.flush()
def build(a,b):
    cfg=config(a,b)
    target=Path('output/Nemotron-Labs-Cascade3-G3-Experts.gguf')
    tmp=target.with_suffix('.partial')
    assert not target.exists()
    items=[item(t.name,cfg.get(t.name)) for t in base.tensors]
    write(tmp,metadata(base),items)
    check=gguf.GGUFReader(str(tmp))
    assert len(check.tensors)==447
    for t,(name,shape,q,data) in zip(check.tensors,items):
        assert t.name==name and entry(t)[1]==shape and t.tensor_type==q
        assert np.array_equal(data.reshape(-1),t.data.reshape(-1))
    assert tmp.stat().st_size==base.data.nbytes+int((a*126.5+b*33)*2**20)
    del t,check
    gc.collect()
    tmp.rename(target)
    (folder/'selection.json').write_text(json.dumps(cfg,indent=2))
    print(target,target.stat().st_size,cfg)
if sys.argv[1]=='build':build(*map(int,sys.argv[2:]))
else:screen()

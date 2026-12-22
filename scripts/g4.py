"""G3 anchored one-tensor toggles and grouped validation."""
import csv,re,sys,time,subprocess,tempfile,json,gc
from eg_gguf import *
out=Path('benchmarks/g4-study')
cache=Path('benchmarks/g3-study')
Q=gguf.GGMLQuantizationType
base=gguf.GGUFReader('output/Nemotron-Labs-Cascade3-G3-Experts.gguf')
T={t.name:t for t in base.tensors}
names=[x['tensor'] for x in csv.DictReader(open('benchmarks/e-study/ranking.csv'))][::-1]
initial={n for n in names if T[n].tensor_type==Q.IQ3_S}
assert len(T)==447 and len(names)==46 and len(initial)==3
def item(name,s):
    t=T[name]
    if s==(name in initial):return entry(t)
    typ=Q.IQ3_S if s else Q.IQ3_XXS
    f=(cache if s else Path('benchmarks/g-study'))/(name+'.'+typ.name+'.npy')
    deadline=time.monotonic()+600
    while not f.exists():
        if time.monotonic()>deadline:raise RuntimeError(str(f))
        time.sleep(2)
    a=np.load(f,mmap_mode='r')
    block,size=gguf.GGML_QUANT_SIZES[typ]
    assert a.nbytes==int(t.n_elements)//block*size
    return name,entry(t)[1],typ,a
def compare(path,key):
    log=out/(key+'.log')
    with log.open('wb') as f:
        subprocess.run([sys.argv[1],'-m',path,'-c','512','-b','512','--chunks','24','-ngl','99','-fa','on','--n-cpu-moe','0','--kl-divergence-base',out/'mix.kld','--kl-divergence'],stdout=f,stderr=f,check=True)
    txt=log.read_text(encoding='utf8',errors='replace')
    def num(regex):return float(re.findall(regex,txt)[-1])
    return dict(kl=num(r'Mean +KLD:\s*([\d.]+)'),se=num(r'Mean +KLD:\s*[\d.]+\s*±\s*([\d.]+)'),top=num(r'Same top p:\s*([\d.]+)'),ppl=num(r'(?m)^\s*24\s+([\d.]+)\s*±'))
def save(file,rows):
    with (out/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def screen():
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path=lambda i:Path(tmp)/f'candidate-{i:05d}-of-00047.gguf'
        write(path(1),metadata(base),[entry(t) for t in base.tensors if t.name not in names],0,47,447)
        state={}
        def test(s,key):
            result=out/(key+'.json')
            if result.exists():
                previous=json.loads(result.read_text())
                assert previous['s']==sorted(s)
                return previous['metrics']
            for i,n in enumerate(names,2):
                flag=n in s
                if state.get(n)==flag:continue
                value=item(n,flag)
                path(i).unlink(missing_ok=True)
                write(path(i),(0,b''),[value],i-1,47,447)
                state[n]=flag
            for _ in range(300):
                if 'Final estimate: PPL' in (out/'mix.log').read_text(encoding='utf8',errors='replace'):break
                time.sleep(2)
            assert (out/'mix.kld').stat().st_size>1.5e9
            metrics=compare(path(1),key)
            result.write_text(json.dumps(dict(s=sorted(s),metrics=metrics)))
            return metrics
        ref=test(initial,'G3')
        print('G3',ref,flush=True)
        rows=[]
        for i,n in enumerate(names,1):
            m=test(initial^{n},n)
            sign=-1 if n in initial else 1
            row=dict(tensor=n,change='remove' if sign==-1 else 'add',**m,
                     kl_gain=round(sign*(ref['kl']-m['kl']),6),top_gain=round(sign*(m['top']-ref['top']),3),ppl_gain=round(sign*(ref['ppl']-m['ppl']),4))
            rows.append(row)
            print(i,n,row['kl_gain'],row['top_gain'],flush=True)
            save('ranking.csv',sorted(rows,key=lambda r:-r['kl_gain']))
        groups=[]
        def add(s,key):
            m=test(s,key)
            row=dict(key=key,count=len(s),extra_mib=(len(s)-3)*33,**m)
            groups.append(row);save('groups.csv',groups)
            print(row,flush=True)
        add(initial,'G3')
        add(set(),'G2')
        for field,counts in [('kl_gain',[1,2,3,4,6,8,10,12,14]),('top_gain',[3,6,9])]:
            candidates=[r['tensor'] for r in sorted(rows,key=lambda r:-r[field]) if r['tensor'] not in initial and r[field]>0]
            for k in counts:
                if k<=len(candidates):add(initial|set(candidates[:k]),field+str(k))
def probe():
    keys=['kl_gain2','kl_gain4','kl_gain8','kl_gain10']
    allset=set(json.loads((out/'kl_gain10.json').read_text())['s'])-initial
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path=lambda i:Path(tmp)/f'probe-{i:05d}-of-00011.gguf'
        write(path(1),metadata(base),[entry(t) for t in base.tensors if t.name not in allset],0,11,447)
        state={}
        for key in keys:
            s=set(json.loads((out/(key+'.json')).read_text())['s'])
            for i,n in enumerate(sorted(allset),2):
                if state.get(n)==(n in s):continue
                path(i).unlink(missing_ok=True)
                write(path(i),(0,b''),[item(n,n in s)],i-1,11,447)
                state[n]=n in s
            for flags in [[],['--thinking']]:
                subprocess.run([sys.executable,'scripts/eg-code.py',sys.argv[2],*flags,key],env=dict(os.environ,G4_SPLIT=str(path(1))),check=True)
def build(key):
    cfg=set(json.loads((out/(key+'.json')).read_text())['s'])
    assert initial<cfg<=set(names)
    label='G4' if key=='kl_gain6' else 'G4-'+key
    target=Path(f'output/Nemotron-Labs-Cascade3-{label}-Experts.gguf')
    tmp=target.with_suffix('.partial')
    assert not target.exists()
    items=[item(t.name,t.name in cfg) if t.name in names else entry(t) for t in base.tensors]
    write(tmp,metadata(base),items)
    check=gguf.GGUFReader(str(tmp))
    assert len(check.tensors)==447
    for t,(name,shape,q,data) in zip(check.tensors,items):
        assert t.name==name and entry(t)[1]==shape and t.tensor_type==q
        assert np.array_equal(data.reshape(-1),t.data.reshape(-1))
    assert tmp.stat().st_size==base.data.nbytes+(len(cfg)-3)*33*2**20
    del t,check
    gc.collect()
    tmp.rename(target)
    (out/('selection.json' if label=='G4' else label+'.json')).write_text(json.dumps(dict(key=key,initial=sorted(initial),added=sorted(cfg-initial)),indent=2))
    print(target,target.stat().st_size,key)
if sys.argv[1]=='build':build(sys.argv[2])
elif sys.argv[1]=='probe':probe()
else:screen()

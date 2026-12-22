"""Aggregate one-shot outcomes. Paired bootstrap keeps related prompts together."""
from pathlib import Path
import numpy as np,json,csv,itertools,collections,statistics,re
d=Path('benchmarks/oc-eval')
kinds=['G2','G3','G4']
def load(f):return json.loads(f.read_text(encoding='utf8'))
def save(file,rows):
    with (d/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
data=[];memory=[];equiv=[]
spec=load(d/'agent-tasks.json')['tasks']
def equivalent(r):
    if r['reason']=='pass':return True
    if r['reason']!='args':return False
    name,want,_=spec[r['id']]['steps'][0]
    got=json.loads(r['trace'][0]['calls'][0]['function']['arguments'])
    if not isinstance(got,dict):return False
    if name=='glob' and got.get('path','.') in ('.','./') and got.get('pattern','').removeprefix('./')==want['path']+'/'+want['pattern']:
        got=dict(got,path=want['path'],pattern=want['pattern'])
    if name=='grep' and not r['id'].endswith(('01','03','05','07','09','11')) and got.get('literal',False)==False and got.get('pattern')==re.escape(want['pattern']):
        got=dict(got,literal=True,pattern=want['pattern'])
    return got==want
for kind in kinds:
    for suite in ['code','agent','long','flex']:
        folder=d/suite/kind
        if not folder.exists():continue
        grade=d/(('long-' if suite=='long' else '')+kind+'-grade.json')
        if suite not in ('agent','flex') and not grade.exists():continue
        labels={} if suite in ('agent','flex') else {x['id']:x['status'] for x in load(grade)}
        for f in sorted(folder.glob('*.json')):
            r=load(f);k=r['id'];group,idx=k.split('-')
            status=r['reason'] if suite in ('agent','flex') else labels.get(k,'pending')
            if suite=='agent' and group not in ['abstain','workflow']:
                equiv.append(dict(model=kind,id=k,strict=int(status=='pass'),equivalent=int(equivalent(r))))
            length=int(r['finish']=='length')
            if length and status!='pass':status='length'
            data.append(dict(model=kind,suite=suite,id=k,group=group,idx=int(idx),ok=int(status=='pass'),result=status,limit=length,tokens=r['usage']['completion_tokens'],lang=r.get('lang',''),steps=len(r.get('trace',[]))))
        for f in folder.glob('*.meta'):
            meta=load(f);log=f.with_suffix('.log').read_text(encoding='utf8',errors='replace')
            memory.append(dict(model=kind,suite=suite,baseline=meta['baseline'],peak=meta['peak'],delta=meta['peak']-meta['baseline'],gpu53=int('offloaded 53/53' in log),gpu_only=int('splits = 1,' in log and 'CPU_Mapped model buffer' not in log)))
save('results.csv',data)
if equiv:save('equivalent.csv',equiv)
if memory:save('vram.csv',memory)
table=[]
def row(kind,tag,rows):
    n=len(rows)
    if not n:return
    ok=sum(r['ok'] for r in rows)
    table.append(dict(model=kind,task=tag,n=n,passed=ok,pct=round(100*ok/n,2),length=sum(r['limit'] for r in rows),other_failed=sum(1 for r in rows if not r['ok'] and not r['limit']),median_gen=statistics.median(r['tokens'] for r in rows)))
for kind in kinds:
    for suite in ['code','agent','long','flex']:
        items=[r for r in data if r['model']==kind and r['suite']==suite]
        row(kind,suite,items)
        for g in sorted(set(r['group'] for r in items)):
            row(kind,suite+'-'+g,[r for r in items if r['group']==g])
        if suite=='agent':
            for lang in ['ja','en']:row(kind,lang,[r for r in items if r['lang']==lang])
            row(kind,'single',[r for r in items if r['group'] not in ['abstain','workflow']])
        if suite=='long':
            ids={r['id'] for r in items}
            row(kind,'short_same',[r for r in data if r['model']==kind and r['suite']=='code' and r['id'] in ids])
save('summary.csv',table)
for r in table:
    if r['task'] in ['code-gen','code-fix','agent','single','agent-abstain','agent-workflow','long','short_same']:print(*r.values())
if len([r for r in data if r['suite'] in ('code','agent')])==3*460:
    rng=np.random.default_rng(1729)
    def blocks(kind):
        sub=[r for r in data if r['model']==kind and r['suite'] in ('code','agent')]
        def arr(g):return np.array([r['ok'] for r in sorted(sub,key=lambda r:r['idx']) if r['group']==g])
        tools=np.array([np.mean([r['ok'] for r in sub if r['suite']=='agent' and r['idx']%12==i]) for i in range(12)])
        return (arr('gen'),arr('fix'),tools)
    def overall(a):return np.mean([x.mean() for x in a])*100
    pairs=[]
    for a,b in itertools.combinations(kinds,2):
        x,y=blocks(a),blocks(b)
        u=rng.integers(164,size=(20000,164));v=rng.integers(12,size=(20000,12))
        diff=100/3*((x[0]+x[1]-y[0]-y[1])[u].mean(axis=1)+(x[2]-y[2])[v].mean(axis=1))
        lo,hi=np.quantile(diff,[.025,.975])
        pairs.append(dict(a=a,b=b,score_a=round(overall(x),3),score_b=round(overall(y),3),diff_pp=round(overall(x)-overall(y),3),lo=round(lo,3),hi=round(hi,3)))
    save('paired.csv',pairs);print(pairs)

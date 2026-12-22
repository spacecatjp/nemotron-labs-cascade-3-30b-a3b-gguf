import sys,subprocess,time,json,socket,urllib.request,gzip,random,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
d=Path('benchmarks/oc-eval')
sys.path.insert(0,str(d/'deps'))
files={'G2':'G2-IQ3_XXS-IQ4_NL-EmbQ5_0','G3':'G3-Experts','G4':'G4-kl_gain10-Experts'}
def problems():
    import duckdb
    gen=[json.loads(x) for x in gzip.open(d/'HumanEval.jsonl.gz')]
    data=duckdb.read_parquet(str(d/'pack.parquet'))
    fix=[dict(zip(data.columns,x)) for x in data.fetchall()]
    out={}
    for a,rows in [('gen',gen),('fix',fix)]:
        for r in rows:out[a+'-'+r['task_id'].split('/')[-1]]=r
    assert len(out)==328
    return out
def code_tasks():
    tasks={}
    for id,r in problems().items():
        fix=id.startswith('fix')
        intro="Fix the bug in this Python implementation to meet the docstring specification." if fix else "Implement this Python function according to the specification."
        prompt=intro+" Return only the full corrected Python source including imports and the function definition, in one python code block. No tests, examples or explanations.\n```python\n"+r['prompt']+(r['buggy_solution'] if fix else '')+"\n```"
        tasks[id]=dict(messages=[dict(role='user',content=prompt)])
    return tasks
def gpu():
    return int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
def run(kind,suite,tasks,parallel,agent=None):
    folder=d/suite/kind
    folder.mkdir(parents=True,exist_ok=True)
    keys=sorted(tasks)
    random.Random(429).shuffle(keys)
    keys=[k for k in keys if not (folder/(k+'.json')).exists()]
    if not keys:return
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=str(s.getsockname()[1])
    url='http://127.0.0.1:'+port
    def client():return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    stamp=str(int(time.time()))
    cmd=[sys.argv[1],'-m','output/Nemotron-Labs-Cascade3-'+files[kind]+'.gguf','-ngl','99','--n-cpu-moe','0','--fit','off','-ot','token_embd.weight=CUDA0','-c','32768','-np',str(parallel),'-fa','on','-b','512','-ub','256','--jinja','--host','127.0.0.1','--port',port,'--alias','cascade3','--cache-ram','0','-lv','4']
    def ask(key,spec):
        body=dict(model='cascade3',temperature=0,seed=1,max_tokens=2048,chat_template_kwargs={'enable_thinking':True})
        body.update(spec)
        req=urllib.request.Request(url+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
        try:
            with client().open(req,timeout=360) as res:reply=json.load(res)
        except urllib.error.HTTPError as e:raise RuntimeError(key,e.read()[:500])
        c=reply['choices'][0];msg=c['message']
        data=dict(id=key,finish=c['finish_reason'],text=msg.get('content') or '',calls=msg.get('tool_calls') or [],usage=reply['usage'])
        return data
    def one(key):
        data=agent(key,tasks[key],ask) if agent else ask(key,tasks[key])
        path=folder/(key+'.json')
        part=path.with_suffix('.tmp')
        part.write_text(json.dumps(data,ensure_ascii=False),encoding='utf8')
        part.rename(path)
        return data
    baseline=gpu()
    print(suite,kind,len(keys),'baseline',baseline,flush=True)
    start=time.monotonic()
    with (folder/(stamp+'.log')).open('wb') as log,(folder/(stamp+'.csv')).open('wb') as csv:
        meter=subprocess.Popen(['nvidia-smi','-i','0','--query-gpu=timestamp,memory.used,utilization.gpu','--format=csv,noheader,nounits','-lms','200'],stdout=csv)
        p=subprocess.Popen(cmd,stdout=log,stderr=log)
        try:
            while True:
                if p.poll()!=None or time.monotonic()-start>180:raise RuntimeError(kind)
                try:
                    with client().open(url+'/health',timeout=2) as h:
                        if h.status==200:break
                except OSError:time.sleep(.5)
            length=tok=0
            with ThreadPoolExecutor(parallel) as pool:
                futures=[pool.submit(one,k) for k in keys]
                for i,f in enumerate(as_completed(futures),1):
                    a=f.result();length+=int(a['finish']=='length');tok+=a['usage']['completion_tokens']
                    if i==1 or i%20==0 or i==len(keys):print(kind,i,'length',length,'tok',tok,'sec',round(time.monotonic()-start,1),flush=True)
        finally:
            for obj in [p,meter]:
                if obj.poll()==None:obj.terminate()
                obj.wait(timeout=25)
    meta=dict(cmd=cmd,baseline=baseline,peak=max(int(x.split(',')[1]) for x in (folder/(stamp+'.csv')).read_text().splitlines() if len(x.split(','))==3),elapsed=time.monotonic()-start)
    (folder/(stamp+'.meta')).write_text(json.dumps(meta))
    print(kind,meta['peak'],flush=True)
if __name__=='__main__':
    suite=sys.argv[2]
    if suite=='long':
        pool=code_tasks()
        ids=random.Random(8675309).sample(range(164),24)
        tasks={k:dict(v,max_tokens=4096) for k,v in pool.items() if int(k.split('-')[1]) in ids}
        (d/'long-ids.json').write_text(json.dumps(ids))
    else:tasks=code_tasks() if suite=='code' else json.loads((d/(suite+'.json')).read_text(encoding='utf8'))
    for kind in sys.argv[3:]:run(kind,suite,tasks,8 if suite=='code' else 4)

import os,sys,shutil,subprocess as sp,json,time,statistics,urllib.request,socket,csv,re
from pathlib import Path
root=Path(__file__).resolve().parent.parent
d=root/'benchmarks/oc-live'
exe=d/'cli/node_modules/opencode-windows-x64/bin/opencode.exe'
py=Path(sys.executable)
git=Path(shutil.which('git'))
bash=git.parent.parent/'bin/bash.exe'
server=Path(shutil.which('llama-server.exe'))
model=root/'output/Nemotron-Labs-Cascade3-G3-Experts.gguf'
base=json.loads((d/'home/config/opencode/opencode.json').read_text())
tools=d/'bin'
tools.mkdir(exist_ok=True)
(tools/'checkrepo').write_text('#!/bin/sh\nexec "'+py.as_posix()+'" -I "'+(d/'verify.py').as_posix()+'" "$@"\n',encoding='utf8',newline='\n')
(tools/'checkrepo.cmd').write_text('@echo off\n"'+str(py)+'" -I "'+str(d/'verify.py')+'" %1\n')
tasks={
'generate':'src/labels.py を新規作成し make_label(text) を実装してください。ASCII英字と数字だけを残して小文字化し、それ以外の連続部分をハイフン1個にします。両端のハイフンは除去し、残らなければ空文字を返します。',
'bug':'送料の境界値にバグがあります。src/shipping.py の fee を調査し、5000円以上で送料無料、5000円未満で800円、負数なら ValueError に修正してください。',
'multi':'src/orders.py に active_total(orders) を追加し、status が cancelled の注文だけを除いて amount を合計してください。src/report.py の summarize でこれを呼び、元の全件数 count に active_total キーを追加してください。入力は辞書のリストで、破壊的変更はしないこと。',
'lookup':'ファイルは変更せず、grep で docs 配下の ROUTE_OVERRIDE を検索し、該当ファイルを read で読んで値を確認してください。最後に bash で checkrepo all を実行し、その結果と設定値を報告してください。'}
for k in list(tasks)[:3]:tasks[k]+=' 実際にファイルを変更した後、bash で checkrepo '+k+' をそのまま実行し、失敗した場合は修正してください。'
def gpu():return int(sp.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits']))
def main(name,ctx,kv,think,ub='256',budget='-1'):
    ctx=int(ctx);out=d/name;out.mkdir()
    repo=out/'repo';shutil.copytree(d/'seed',repo)
    (repo/'README.md').write_text('Python 3. Import modules directly from src. Run tests with parcel_test (suite generate, bug, multi, or all). Only edit files in src. No dependencies.\n')
    env={k:v for k,v in os.environ.items() if not k.upper().startswith(('OPENCODE','ANTHROPIC','OPENAI','GITHUB','AWS_','AZURE_','GOOGLE','GEMINI','NPM_'))}
    home=out/'home';home.mkdir()
    env.update(HOME=str(home),USERPROFILE=str(home),XDG_CONFIG_HOME=str(home/'config'),XDG_CACHE_HOME=str(home/'cache'),XDG_STATE_HOME=str(home/'state'),XDG_DATA_HOME=str(home/'data'),OPENCODE_GIT_BASH_PATH=str(bash),SHELL=str(bash),GIT_CONFIG_NOSYSTEM='1',GIT_CONFIG_GLOBAL='NUL')
    for key in ['AUTOUPDATE','MODELS_FETCH','DEFAULT_PLUGINS','CLAUDE_CODE','LSP_DOWNLOAD','SHARE','EXTERNAL_CONTEXT']:env['OPENCODE_DISABLE_'+key]='1'
    env['PATH']=str(tools)+';'+str(bash.parent)+';'+os.environ['PATH']
    def gitcmd(*args):return sp.check_output([git,*args],cwd=repo,env=env,stderr=sp.STDOUT).decode(errors='replace')
    gitcmd('init','-q');gitcmd('add','.');gitcmd('-c','user.name=Local Test','-c','user.email=test@example.invalid','commit','-qm','Test fixture')
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=str(s.getsockname()[1])
    url='http://127.0.0.1:'+port
    local=base['provider']['local']
    local['options']['baseURL']=url+'/v1'
    info=local['models']['cascade3']
    info['limit']['context']=ctx
    info['options']['chat_template_kwargs']['enable_thinking']=think=='on'
    base['permission']['bash']='deny'
    base['permission']['parcel_test']='allow'
    base['mcp']={'parcel':dict(type='local',command=[str(py),'-I',str(d/'parcel-mcp.py'),str(repo)],enabled=True,timeout=30000)}
    base['agent']['build']['prompt']="You are an OpenCode coding agent on Windows. Work only in the current Git checkout. Always pass project-relative paths to tools, e.g. src/shipping.py. Do not prepend a root or drive. Use read before edit, write for new files, grep for content. Use parcel_test for verification. No shell commands. Stop after the requested test succeeds. Respond in Japanese."
    absolute=name[-1] in 'cdef'
    if absolute:
        base['agent']['build']['prompt']=f"You are a Windows coding agent in {repo.as_posix()}. Use the exact D:/ paths in the user request. Before editing, read the existing target files only. Use write for new files. Use parcel_test for verification. No shell. Stop after verification. Respond in Japanese."
    cfg=home/'config/opencode/opencode.json';cfg.parent.mkdir(parents=True)
    cfg.write_text(json.dumps(base,indent=2),encoding='utf8')
    def verify(k):return sp.run([py,'-I',d/'verify.py',k],cwd=repo,stdout=sp.PIPE,stderr=sp.STDOUT,timeout=40)
    before=verify('all')
    (out/'before.txt').write_bytes(before.stdout)
    assert before.returncode!=0
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    cmd=[str(server),'-m',str(model),'-ngl','99','--n-cpu-moe','0','--fit','off','-ot','token_embd.weight=CUDA0','-c',str(ctx),'-np','1','-fa','on','-b','512','-ub',ub,'-ctk',kv,'-ctv',kv,'--reasoning',think,'--reasoning-budget',budget,'--jinja','--host','127.0.0.1','--port',port,'--alias','cascade3','-lv','4']
    report=dict(cmd=cmd,baseline=statistics.median(gpu() for _ in range(3)),tasks={})
    def save():
        (out/'result.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    save()
    def post(endpoint,payload):
        req=urllib.request.Request(url+endpoint,json.dumps(payload).encode(),{'Content-Type':'application/json'})
        return json.load(client.open(req,timeout=200))
    with (out/'llama.log').open('wb') as log,(out/'gpu.csv').open('wb') as vr:
        meter=sp.Popen(['nvidia-smi','-i','0','--query-gpu=timestamp,memory.used,utilization.gpu','--format=csv,noheader,nounits','-lms','100'],stdout=vr)
        p=sp.Popen(cmd,stdout=log,stderr=log)
        try:
            deadline=time.monotonic()+120
            while True:
                if p.poll()!=None or time.monotonic()>deadline:raise RuntimeError('server startup')
                try:
                    if client.open(url+'/health',timeout=2).status==200:break
                except OSError:time.sleep(.4)
            report['ready']=gpu()
            print(name,'ready',report['ready'],flush=True)
            for k,prompt in tasks.items():
                tag='all' if k=='lookup' else k
                scope={'generate':'src/labels.py','bug':'src/shipping.py','multi':'src/orders.py, src/report.py','lookup':'docs'}[k]
                prompt=prompt.replace('bash で checkrepo '+tag+' をそのまま実行','parcel_test ツールを suite='+tag+' で実行').replace('bash で checkrepo all を実行','parcel_test ツールを suite=all で実行')
                prompt+='\n作業先は現在のGitリポジトリです。ツールには次の相対パスをそのまま渡してください: '+scope+'。先頭に / やディレクトリを補わないでください。指定されたテストだけを実行し、成功したら終了してください。'
                if absolute:
                    prompt=prompt.split('\n')[0]
                    for rel in scope.split(', '):prompt=prompt.replace(rel,(repo/rel).as_posix())
                    prompt+='\nWindows上で動作しています。対象パスは上記の D:/ から始まる絶対パスをそのまま使ってください。対象外の調査は不要です。'
                start=time.monotonic()
                cli=[exe,'run','--pure','--format','json','-m','local/cascade3','--title','Parcel '+k,prompt]
                (out/(k+'.prompt')).write_text(prompt,encoding='utf8')
                with (out/(k+'.jsonl')).open('wb') as f,(out/(k+'.err')).open('wb') as err:
                    try:rc=sp.run(cli,cwd=repo,env=env,stdout=f,stderr=err,timeout=45).returncode
                    except sp.TimeoutExpired:rc=-1
                elapsed=time.monotonic()-start
                events=[]
                for line in (out/(k+'.jsonl')).read_text(encoding='utf8',errors='replace').splitlines():
                    try:events.append(json.loads(line))
                    except ValueError:pass
                calls=[(x['part']['tool'],x['part']['state']['status']) for x in events if x.get('type')=='tool_use']
                text=''.join(x['part']['text'] for x in events if x.get('type')=='text')
                errors=[x for x in events if x.get('type')=='error']
                tag='all' if k=='lookup' else k
                check=verify(tag)
                (out/(k+'.test')).write_bytes(check.stdout)
                passed=check.returncode==0
                if k=='lookup':passed=passed and 'JADE-417' in text and all((t,'completed') in calls for t in ['grep','read','parcel_test'])
                row=dict(rc=rc,seconds=round(elapsed,2),calls=calls,tests=passed,errors=len(errors),answer=text,peak_now=gpu())
                report['tasks'][k]=row;save()
                print(name,k,rc,row['seconds'],calls,passed,'errors',len(errors),text[:70].encode('ascii','replace'),flush=True)
                if k=='generate' and not calls and (errors or rc!=0 or not events):raise RuntimeError('CLI startup')
            gitcmd('add','-N','src')
            (out/'changes.diff').write_text(gitcmd('diff','--','src'),encoding='utf8')
            report['files']=gitcmd('status','--porcelain').splitlines()
            report['agent_peak']=max(int(x[1]) for x in csv.reader((out/'gpu.csv').open()) if len(x)==3 and x[1].strip().isdigit())
            tokens=post('/tokenize',{'content':(root/'imatrix/coding.txt').read_text(encoding='utf8'),'add_special':False,'parse_special':False})['tokens']
            n=ctx-256
            res=post('/completion',dict(prompt=(tokens*(1+n//len(tokens)))[:n],n_predict=128,ignore_eos=True,cache_prompt=False,temperature=0,seed=1))
            report['timings']=res['timings']
            assert not res.get('truncated') and res['timings']['predicted_n']==128 and res['timings']['prompt_n']>=n-1
            time.sleep(1)
        finally:
            for proc in [p,meter]:
                if proc.poll()==None:proc.terminate()
                proc.wait(timeout=20)
            report['peak']=max([int(x[1]) for x in csv.reader((out/'gpu.csv').open()) if len(x)==3 and x[1].strip().isdigit()] or [0])
            save()
    print(name,report['peak'],report['files'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])

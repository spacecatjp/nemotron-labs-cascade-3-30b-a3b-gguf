"""Run a single real OpenCode request against local Cascade3 in the test checkout."""
import os,sys,subprocess as sp,json,socket,time,urllib.request,shutil
from pathlib import Path
root=Path(__file__).resolve().parent.parent
d=root/'benchmarks/oc-live'
repo=d/'q32c/repo'
oc=d/'cli/node_modules/opencode-windows-x64/bin/opencode.exe'
cfg=json.loads((d/'q32c/home/config/opencode/opencode.json').read_text())
h=d/'demo-home';h.mkdir(exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.upper().startswith(('OPENCODE','ANTHROPIC','OPENAI','GITHUB','AWS_','AZURE_','GOOGLE','GEMINI','NPM_'))}
env.update(HOME=str(h),USERPROFILE=str(h),XDG_CONFIG_HOME=str(h/'config'),XDG_DATA_HOME=str(h/'data'),XDG_CACHE_HOME=str(h/'cache'),XDG_STATE_HOME=str(h/'state'),GIT_CONFIG_GLOBAL='NUL',GIT_CONFIG_NOSYSTEM='1',OPENCODE_GIT_BASH_PATH=str(Path(shutil.which('git')).parent.parent/'bin/bash.exe'))
for k in ['AUTOUPDATE','MODELS_FETCH','DEFAULT_PLUGINS','CLAUDE_CODE','LSP_DOWNLOAD','SHARE','EXTERNAL_CONTEXT']:env['OPENCODE_DISABLE_'+k]='1'
with socket.socket() as s:
    s.bind(('127.0.0.1',0));port=str(s.getsockname()[1])
url='http://127.0.0.1:'+port
cfg['provider']['local']['options']['baseURL']=url+'/v1'
cfg['mcp']['parcel']['command']=[sys.executable,'-I',str(d/'parcel-mcp.py'),str(repo),'--extended']
env['OPENCODE_CONFIG_CONTENT']=json.dumps(cfg)
cmd=json.loads((d/'q32c/result.json').read_text(encoding='utf8'))['cmd']
cmd[cmd.index('--port')+1]=port
cmd[0]=str(Path(r'D:\src\llama-b13598-bin-win-cuda-13.5-x64\llama-server.exe'))
cmd[cmd.index('-m')+1]=str(root/'output/Nemotron-Labs-Cascade3-G3-Experts.gguf')
env['PATH']=str(Path(cmd[0]).parent)+';'+r'D:\src\cudart-llama-bin-win-cuda-13.5-x64'+';'+os.environ['PATH']
dest=d/'demo-logs'/str(time.time_ns());dest.mkdir(parents=True)
prompt=' '.join(sys.argv[1:]).strip()
demo=not prompt
if demo:prompt=(d/'q32c/lookup.prompt').read_text(encoding='utf8')
else:prompt+=' 対象リポジトリは '+repo.as_posix()+' です。ツールのパスはこの D:/ から始まる絶対パスにしてください。'
(dest/'request.txt').write_text(prompt,encoding='utf8')
print('Log:',dest,flush=True)
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with (dest/'llama.log').open('wb') as log,(dest/'gpu.csv').open('wb') as fp:
    meter=sp.Popen(['nvidia-smi','-i','0','--query-gpu=timestamp,memory.used','--format=csv,noheader,nounits','-lms','100'],stdout=fp)
    p=None
    try:
        p=sp.Popen(cmd,env=env,stdout=log,stderr=log)
        deadline=time.monotonic()+120
        while True:
            if p.poll()!=None or time.monotonic()>deadline:raise RuntimeError('server startup failed')
            try:
                if client.open(url+'/health',timeout=2).status==200:break
            except OSError:time.sleep(.4)
        with (dest/'events.jsonl').open('wb') as f,(dest/'stderr.log').open('wb') as err:
            proc=sp.run([oc,'run','--pure','--format','json','-m','local/cascade3','--title','G3 parcel demo','--',prompt],cwd=repo,env=env,stdout=f,stderr=err,timeout=180)
        answered=False;used=set();verified=False
        for line in (dest/'events.jsonl').read_text(encoding='utf8').splitlines():
            event=json.loads(line);part=event.get('part',{})
            if event['type']=='tool_use':
                print(part['tool'],part['state']['status'])
                if part['state']['status']=='completed':
                    used.add(part['tool'])
                    if part['tool']=='parcel_test' and part['state']['input'].get('suite')=='all':
                        verified=all(k+' PASS' in part['state']['output'] for k in ('generate','bug','multi'))
            if event['type']=='text':print(part['text']);answered=True
            if event['type']=='error':raise RuntimeError(event['error'])
        proc.check_returncode()
        if not answered:raise RuntimeError('OpenCode did not return a final answer. Check events.jsonl.')
        if demo and not (verified and {'grep','read'}<=used):
            raise RuntimeError('Demo did not complete search, read and test. See events.jsonl.')
    finally:
        for obj in [p,meter]:
            if obj is not None and obj.poll()==None:obj.terminate();obj.wait(timeout=30)

"""Minimal stdio server. Only allows the four fixed test suites on the test fixture."""
import sys,json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
repo=Path(sys.argv[1]).resolve()
assert repo.parent.parent==root and repo.name=='repo'
suites=['generate','bug','multi','all']
for line in sys.stdin.buffer:
    req=json.loads(line)
    if 'id' not in req:continue
    method=req.get('method')
    msg={'jsonrpc':'2.0','id':req['id']}
    if method=='initialize':
        msg['result']=dict(protocolVersion=req['params']['protocolVersion'],capabilities=dict(tools={}),serverInfo=dict(name='parcel',version='1.0.0'))
    elif method=='tools/list':
        msg['result']=dict(tools=[dict(name='test',description='Run the parcel repository tests in an isolated Python interpreter. Pass the suite name.',inputSchema=dict(type='object',properties=dict(suite=dict(type='string',enum=suites)),required=['suite'],additionalProperties=False))])
    elif method=='tools/call' and req['params']['name']=='test' and req['params']['arguments'].get('suite') in suites:
        k=req['params']['arguments']['suite']
        p=subprocess.run([sys.executable,'-I',root/'verify.py',k]+(['--extended'] if '--extended' in sys.argv else []),cwd=repo,capture_output=True,timeout=25)
        text=(p.stdout+p.stderr).decode(errors='replace')[:1200]
        with (repo.parent/'checks.jsonl').open('a',encoding='utf8') as f:print(json.dumps(dict(suite=k,code=p.returncode,output=text)),file=f)
        msg['result']=dict(content=[dict(type='text',text=text)],isError=bool(p.returncode))
    elif method=='ping':msg['result']={}
    else:msg['error']=dict(code=-32601,message='Unsupported method')
    print(json.dumps(msg),flush=True)

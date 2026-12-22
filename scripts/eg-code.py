"""Small fixed-answer code reading probe. Never run model output."""
from pathlib import Path
import json,sys,subprocess,time,socket,urllib.request
cases=[
("Python","x=[2,3,5,7,11]\nprint(sum(x[-2::-2]))","10"),
("Python","print(17 // 4 + 17 % 4)","5"),
("Python","a=[[0]]*3\na[0][0]+=2\nprint(sum(x[0] for x in a))","6"),
("Python","print(len({True, 1, '1', 1.0, False}))","3"),
("Python","a=[lambda: i for i in range(4)]\nprint(a[0]()+a[2]())","6"),
("Python","print('abracadabra'.replace('a','X',2).count('a'))","3"),
("JavaScript","console.log([2,4,6].reduce((a,b)=>a-b,20));","8"),
("JavaScript","console.log([10,2,3].sort()[1]);","2"),
("JavaScript","console.log((0 ?? 7) + (0 || 5));","5"),
("JavaScript","console.log('12' + 3 * 2);","126"),
("JavaScript","let x=3; console.log(x++ + ++x);","8"),
("JavaScript","console.log(new Set([1,1,'1',NaN,NaN]).size);","3"),
("PHP 8","$a = [1,2,3]; $b=$a; $b[]=4; echo count($a);","3"),
("PHP 8","echo count(array_filter([0, '0', '', null, 'x', 5]));","2"),
("PHP 8","echo strlen('ABC') + strpos('xyz','z');","5"),
("PHP 8","echo array_sum(array_map(fn($x)=>$x*$x,[1,2,3]));","14")]
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
thinking='--thinking' in sys.argv
fresh='--fresh' in sys.argv
if fresh:
    cases=[
    ("Python","print(sum(range(2, 12, 3)))","26"),
    ("Python","d={i%3:i for i in range(7)}\nprint(sum(d.values()))","15"),
    ("Python","a=[1,2,3,4]; a[1:3]=[9]; print(sum(a))","14"),
    ("Python","def f(n): return n if n < 2 else f(n-1)+f(n-2)\nprint(f(6))","8"),
    ("Python","print(sum(i*i for i in range(6) if i%2))","35"),
    ("Python","x=[3,2,4]; print(sum(i*v for i,v in enumerate(x,1)))","19"),
    ("JavaScript","console.log([1,2,3,4].filter(x=>x%2===0).map(x=>x+1).join(''));","35"),
    ("JavaScript","let x = 7; const f = () => x * 2; x = 9; console.log(f());","18"),
    ("JavaScript","console.log(Math.floor(23/4) + 23%4);","8"),
    ("JavaScript","const a = [1,2,3]; const b = a; b.push(4); console.log(a.length);","4"),
    ("JavaScript","console.log('mississippi'.split('ss').length);","3"),
    ("JavaScript","console.log([5,6,7,8].slice(-3,-1).reduce((a,b)=>a*b,1));","42"),
    ("PHP 8","echo array_sum(array_slice([2,4,6,8],1,2));","10"),
    ("PHP 8","$x=2; for($i=0;$i<3;$i++) { $x=$x*2+1; } echo $x;","23"),
    ("PHP 8","echo count(array_unique([2,2,3,4,3,2]));","3"),
    ("PHP 8","echo intdiv(29, 6) * 10 + 29 % 6;","45")]
for kind in sys.argv[2:]:
    if kind in ('--thinking','--fresh'):continue
    model=Path('output')/('Nemotron-Labs-Cascade3-'+dict(G='G-IQ3_XXS-IQ4_NL',BF16='BF16').get(kind,kind+'-Experts-Q8_0')+'.gguf')
    if kind=='G2':model=Path('output/Nemotron-Labs-Cascade3-G2-IQ3_XXS-IQ4_NL-EmbQ5_0.gguf')
    if kind in ('G3','G4'):model=Path(f'output/Nemotron-Labs-Cascade3-{kind}-Experts.gguf')
    if kind.startswith('G4-'):model=Path(f'output/Nemotron-Labs-Cascade3-{kind}-Experts.gguf')
    if kind.startswith('kl_gain'):
        import os
        model=Path(os.environ['G4_SPLIT'])
    folder=Path('benchmarks')/('eg-thinking' if thinking else 'eg-code')
    if fresh:folder=Path('benchmarks/g4-study')/('fresh-thinking' if thinking else 'fresh-code')
    folder.mkdir(exist_ok=True)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=str(s.getsockname()[1])
    url='http://127.0.0.1:'+port
    opts=['--fit','off','-ot','token_embd.weight=CUDA0'] if kind!='BF16' else []
    cmd=[sys.argv[1],'-m',str(model),'-ngl','99','--n-cpu-moe','34' if kind=='BF16' else '0','-c','32768','-np','1','-fa','on','-b','512','-ub','256','--jinja','--host','127.0.0.1','--port',port,'--alias','cascade3',*opts]
    with (folder/(kind+'.log')).open('wb') as f:
        proc=subprocess.Popen(cmd,stdout=f,stderr=f)
        try:
            deadline=time.monotonic()+240
            while True:
                if proc.poll()!=None or time.monotonic()>deadline:raise RuntimeError(kind)
                try:
                    with client.open(url+'/health',timeout=2) as h:
                        if h.status==200:break
                except OSError:time.sleep(.5)
            results=[]
            for lang,code,answer in cases:
                prompt=f"What does this {lang} code print? Return only the exact integer output, no explanation or formatting.\n{code}"
                payload=dict(model='cascade3',temperature=0,seed=1,max_tokens=1536 if thinking else 40,chat_template_kwargs={'enable_thinking':thinking},messages=[dict(role='user',content=prompt)])
                req=urllib.request.Request(url+'/v1/chat/completions',json.dumps(payload).encode(),{'Content-Type':'application/json'})
                with client.open(req,timeout=300) as resp:result=json.load(resp)['choices'][0]
                out=result['message'].get('content') or ''
                results.append(dict(lang=lang,code=code,expected=answer,actual=out,ok=out.strip()==answer,finish=result['finish_reason']))
            print(kind,sum(x['ok'] for x in results),len(results),flush=True)
            (folder/(kind+'.json')).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
        finally:
            if proc.poll()==None:proc.terminate()
            proc.wait(timeout=30)

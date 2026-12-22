"""VRAM budget test. This does not set an artificial cap on the device."""
import csv,json,sys,statistics,time,socket,subprocess,urllib.request,re
from datetime import datetime
from pathlib import Path

exe,stamp,contexts,*kinds=sys.argv[1:]
folder=Path("benchmarks")/("residency-"+stamp)
folder.mkdir()
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def gpu():
    return int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True).strip())
def now():
    return datetime.now().isoformat(timespec="milliseconds")
def probe(kind,ctx):
    tag=f"{kind}-{ctx}"
    model=Path(f"output/Nemotron-Labs-Cascade3-{kind}-Experts-Q8_0.gguf")
    if kind=="G": model=Path("output/Nemotron-Labs-Cascade3-G-IQ3_XXS-IQ4_NL.gguf")
    if kind=="G2": model=Path("output/Nemotron-Labs-Cascade3-G2-IQ3_XXS-IQ4_NL-EmbQ5_0.gguf")
    if kind=="G3" or kind.startswith("G4"): model=Path(f"output/Nemotron-Labs-Cascade3-{kind}-Experts.gguf")
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=str(s.getsockname()[1])
    def post(endpoint,body):
        req=urllib.request.Request("http://127.0.0.1:"+port+endpoint,json.dumps(body).encode(),{"Content-Type":"application/json"})
        with client.open(req,timeout=200) as f:return json.load(f)
    cmd=[exe,"-m",str(model),"-ngl","99","--n-cpu-moe","0","--fit","off",
         "-ot","token_embd.weight=CUDA0","-c",str(ctx),"-np","1","-fa","on","-b","512","-ub","256",
         "--jinja","--host","127.0.0.1","--port",port,"--alias","cascade3","-lv","4"]
    logfile=folder/(tag+".log")
    vrfile=folder/(tag+".csv")
    before=statistics.median([gpu() for _ in range(5)])
    info=dict(model=kind,ctx=ctx,baseline=before,start=now())
    with vrfile.open("x") as vr, logfile.open("xb") as log:
        meter=subprocess.Popen(["nvidia-smi","-i","0","--query-gpu=timestamp,memory.used,utilization.gpu","--format=csv,noheader,nounits","-lms","100"],stdout=vr)
        try:
            server=subprocess.Popen(cmd,stdout=log,stderr=log)
            info["pid"]=server.pid
            print(tag,"server PID",server.pid,flush=True)
            try:
                deadline=time.monotonic()+150
                while True:
                    if server.poll() is not None or time.monotonic()>deadline:
                        raise RuntimeError("Cannot start server: "+str(logfile))
                    try:
                        with client.open("http://127.0.0.1:"+port+"/health",timeout=2) as f:
                            if f.status==200:break
                    except OSError:time.sleep(.4)
                info["ready"]=now()
                info["ready_mib"]=gpu()
                # Use identical source tokens for every load, never execute the generated completion.
                raw=Path("imatrix/coding.txt").read_text(encoding="utf8")
                tokens=post("/tokenize",dict(content=raw,add_special=False,parse_special=False))["tokens"]
                length=ctx-256
                prompt=(tokens*((length//len(tokens))+1))[:length]
                info["request"]=now()
                reply=post("/completion",dict(prompt=prompt,n_predict=128,ignore_eos=True,cache_prompt=False,temperature=0,seed=1))
                info["finish"]=now()
                info["timings"]=reply["timings"]
                info["truncated"]=reply.get("truncated")
                if reply.get("truncated") or reply["timings"]["prompt_n"]<length-1 or reply["timings"]["predicted_n"]<128:
                    raise ValueError(info)
                time.sleep(1.3)
                info["tail_mib"]=gpu()
            finally:
                if server.poll() is None:server.terminate()
                server.wait(timeout=20)
        finally:
            if meter.poll() is None:meter.terminate()
            meter.wait(timeout=10)
    info["end"]=now()
    lines=logfile.read_text(encoding="utf8",errors="replace").splitlines()
    info["buffers"]=[x for x in lines if "buffer size" in x or "offloaded " in x or "override" in x and "token_embd" in x]
    if not any("offloaded 53/53" in x for x in lines) or any("CPU" in x and "model buffer size" in x for x in lines):
        raise RuntimeError(str(info["buffers"]))
    with vrfile.open() as f:
        rows=[r for r in csv.reader(f) if len(r)==3 and r[1].strip().isdigit()]
    info["peak_mib"]=max(int(r[1]) for r in rows)
    info["delta_mib"]=info["peak_mib"]-before
    info["margin_mib"]=16384-info["peak_mib"]
    info["samples"]=len(rows)
    print(json.dumps(info),flush=True)
    with (folder/"results.jsonl").open("a",encoding="utf8") as f:print(json.dumps(info),file=f)
for ctx in map(int,contexts.split(",")):
    for kind in kinds:probe(kind,ctx)

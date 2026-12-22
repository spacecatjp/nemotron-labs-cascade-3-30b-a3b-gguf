import json, socket, subprocess, sys, time, urllib.request, threading, shutil
from pathlib import Path

exe, model, ctx, cpu, stamp = sys.argv[1:6]
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = str(s.getsockname()[1])
base = "http://127.0.0.1:" + port
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
cmd = [exe, "-m", model, "-ngl", "99", "--n-cpu-moe", cpu, "-c", ctx, "-np", "1",
       "-fa", "on", "-b", "512", "-ub", "256", "--jinja", "--host", "127.0.0.1",
       "--port", port, "--alias", "cascade3"]
tool = {"type":"function","function":{"name":"get_order","description":"Look up an order by ID",
        "parameters":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}}}
tests = [
    ("ja", "「おはよう」を丁寧な日本語に直してください。答えだけ書いてください。"),
    ("code", "Write one line of TypeScript defining a function named double that returns twice its numeric argument. Code only."),
    ("tool", "Call get_order for order number 42. Do not answer in text.")]
log = Path(f"logs/server-test-{stamp}.log")
stop = threading.Event()
def monitor():
    if not shutil.which("nvidia-smi"): return
    with open(f"benchmarks/gpu-{stamp}.csv","x") as out:
        print("unix_time,gpu_index,used_MiB,gpu_percent",file=out)
        while not stop.is_set():
            sample=subprocess.run(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu",
                                   "--format=csv,noheader,nounits"],capture_output=True,text=True)
            for line in sample.stdout.splitlines():
                print(time.time(),line,sep=",",file=out,flush=True)
            stop.wait(.5)
print(log, model, ctx)
with log.open("xb") as stream, Path(f"benchmarks/smoke-{stamp}.jsonl").open("x",encoding="utf8") as report:
    server = subprocess.Popen(cmd,stdout=stream,stderr=stream)
    worker = threading.Thread(target=monitor,daemon=True)
    worker.start()
    try:
        deadline = time.monotonic()+240
        while True:
            if server.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError(f"Server failed to start. See {log}")
            try:
                with client.open(base+"/health",timeout=2) as health:
                    if health.status==200: break
            except (OSError,TimeoutError):
                time.sleep(1)
        valid = True
        for label,prompt in tests:
            body = dict(model="cascade3",stream=True,temperature=0,max_tokens=160,
                        chat_template_kwargs={"enable_thinking":False},
                        messages=[dict(role="user",content=prompt)])
            if label=="tool":
                body["tools"]=[tool]
                body["chat_template_kwargs"]["enable_thinking"]=True
                body["max_tokens"]=512
            req=urllib.request.Request(base+"/v1/chat/completions",json.dumps(body).encode(),
                                       {"Content-Type":"application/json"})
            start=time.perf_counter()
            first=None
            content=name=arguments=""
            with client.open(req,timeout=120) as response:
                for line in response:
                    if not line.startswith(b"data: "): continue
                    if line[6:].strip()==b"[DONE]": break
                    event=json.loads(line[6:])
                    if not event.get("choices"): continue
                    delta=event["choices"][0].get("delta",{})
                    if any(delta.get(k) for k in ("content","reasoning_content","tool_calls")) and first is None:
                        first=round(1000*(time.perf_counter()-start),2)
                    content+=delta.get("content") or ""
                    for call in delta.get("tool_calls",[]):
                        fn=call.get("function",{})
                        name+=fn.get("name") or ""
                        arguments+=fn.get("arguments") or ""
            if label=="ja": ok="ございます" in content
            if label=="code": ok="double" in content and "number" in content
            if label=="tool":
                try: ok=name=="get_order" and json.loads(arguments)=={"id":42} and "</think>" not in content
                except ValueError: ok=False
            row=dict(test=label,model=model,context=int(ctx),ttft_ms=first,content=content,
                     function=name,arguments=arguments,ok=ok)
            print(json.dumps(row))
            print(json.dumps(row,ensure_ascii=False),file=report,flush=True)
            valid &= ok
        if not valid:
            print("WARNING: one or more responses failed. See JSONL.")
            if "--record-failures" not in sys.argv[6:]: raise RuntimeError("Check recorded responses")
    finally:
        stop.set()
        if server.poll() is None:
            server.terminate()
            server.wait(timeout=20)
        worker.join(timeout=3)

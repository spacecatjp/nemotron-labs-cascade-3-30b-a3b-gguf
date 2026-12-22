from pathlib import Path
import csv,json,re,sys
idx=Path(sys.argv[1])
root=idx.resolve().parent
rows=list(csv.DictReader(idx.open(encoding="utf-8-sig")))
data={}
for row in rows:
    model=row["variant"]
    phase=row["phase"]
    record=data.setdefault(model,{"speed":{}, "vram":{}})
    record["vram"][phase]={k:int(row[k]) for k in ("baseline","peak","increase")}
    log=row["log"]
    stamp=log.split("-",1)[1].removesuffix(".log")
    if phase in ("depth","base"):
        for line in (root/f"bench-{stamp}.jsonl").read_text(encoding="utf-8-sig").splitlines():
            test=json.loads(line)
            assert model in test["model_filename"]
            assert test["n_gpu_layers"]==99 and test["n_cpu_moe"]==int(row.get("cpu_moe") or 0) and test["flash_attn"]
            record["cpu_moe"]=test["n_cpu_moe"]
            assert len(test["samples_ts"])==(3 if phase=="base" else 1)
            key="pp" if test["n_prompt"] else "tg"
            assert (test["n_prompt"],test["n_gen"])==((512,0) if key=="pp" else (0,128))
            depth=test["n_depth"]
            record["speed"].setdefault(depth,{})[key]=test["avg_ts"]
            if not depth: record["speed"][depth][key+"_sd"]=test["stddev_ts"]
    if phase=="smoke":
        record["responses"]=[json.loads(line) for line in (root/f"smoke-{stamp}.jsonl").read_text(encoding="utf8").splitlines()]
    if phase=="quality":
        text=(root.parent/"logs"/log).read_text(encoding="utf-8-sig")
        for k,pattern in [("ppl","Final estimate: PPL ="),("kl","Mean +KLD:"),("same_top","Same top p:")]:
            record[k]=float(re.findall(pattern+r"\s*([0-9.]+)",text)[-1])
order=[k for k in ("Q3A","Q3B","Q3C","Q4_0","IQ4_NL","Q5_0","Q4_K_M","Q8_0") if k in data]
print("pp then tg:",order)
for depth in [0,8192,16384,32768,65536,131072]:
    values=[]
    for metric in ("pp","tg"):
        for k in order:
            values.append(f"{data[k]['speed'][depth][metric]:,.2f}")
    print("|",depth,"|"," | ".join(values),"|")
for model,record in data.items():
    print(model,record["ppl"],record["kl"],record["same_top"],record["speed"][0])
    print(record["vram"])
    print([(x["test"],x["ok"],x["ttft_ms"]) for x in record["responses"]])
with idx.with_suffix(".json").open("x",encoding="utf8") as out:
    json.dump(data,out,ensure_ascii=False,indent=2)

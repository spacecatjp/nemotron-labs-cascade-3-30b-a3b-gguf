import csv,json,re,subprocess,sys,os,tempfile,time
from eg_gguf import *

binpath=Path(sys.argv[1])
load_native(binpath)
dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True)
exe=binpath/"llama-perplexity.exe"
base=gguf.GGUFReader("output/Nemotron-Labs-Cascade3-IQ4_NL-Experts-Q8_0.gguf")
bf={t.name:t for t in gguf.GGUFReader("output/Nemotron-Labs-Cascade3-BF16.gguf").tensors}
low={t.name:t for t in gguf.GGUFReader("output/Nemotron-Labs-Cascade3-Q3C-Experts-Q8_0.gguf").tensors}
experts=[t for t in base.tensors if "_exps." in t.name]
assert len(experts)==46
common=["-c","512","-b","512","--chunks","10","-ngl","99","-fa","on","--n-cpu-moe","0"]
def call(model,tag,args):
    log=dest/(tag+".log")
    with log.open("wb") as f:
        p=subprocess.run([exe,"-m",model,*common,*args],stdout=f,stderr=f)
    text=log.read_text(encoding="utf8",errors="replace")
    if p.returncode:raise RuntimeError(text[-1800:])
    return text
def score(model,tag,ref):
    text=call(model,tag,["--kl-divergence-base",ref,"--kl-divergence"])
    def num(pattern):return float(re.findall(pattern,text)[-1])
    return dict(kl=num(r"Mean +KLD:\s*([\d.]+)"),se=num(r"Mean +KLD:\s*[\d.]+\s*±\s*([\d.]+)"),same_pct=num(r"Same top p:\s*([\d.]+)"))
def main():
    with tempfile.TemporaryDirectory(prefix="parts-",dir=dest) as tmp:
        work=Path(tmp)
        def part(i):return work/f"measure-{i+1:05d}-of-00047.gguf"
        write(part(0),metadata(base),[entry(t) for t in base.tensors if "_exps." not in t.name],0)
        for i,t in enumerate(experts,1):write(part(i),(0,b""),[entry(t)],i)
        print("Prepared IQ4 split",flush=True)
        ref=work/"reference.kld"
        text=call(part(0),"reference",["-f","imatrix/coding.txt","--kl-divergence-base",ref])
        if not ref.exists() or ref.stat().st_size<1e8:raise RuntimeError(text[-1200:])
        print("IQ4 baseline",score(part(0),"self",ref),flush=True)
        results=[]
        for i,t in enumerate(experts,1):
            result=dest/(t.name+".json")
            if result.exists():
                results.append(json.loads(result.read_text()))
                continue
            other=low[t.name]
            if other.tensor_type.name=="Q2_0":
                e=entry(other)
                if i==2:assert np.array_equal(q2(bf[t.name])[3].reshape(-1),other.data.reshape(-1))
            else:e=q2(bf[t.name])
            assert e[2].name=="Q2_0" and e[1]==entry(t)[1]
            spare=work/"original.gguf"
            part(i).rename(spare)
            write(part(i),(0,b""),[e],i)
            row=dict(tensor=t.name,block=int(t.name.split(".")[1]),direction=t.name.split("_")[1],**score(part(0),t.name,ref))
            result.write_text(json.dumps(row))
            results.append(row)
            print(i,row,flush=True)
            part(i).unlink()
            spare.rename(part(i))
        results.sort(key=lambda a:a["kl"])
        with (dest/"ranking.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader();writer.writerows(results)
        for i,t in enumerate(experts,1):
            if t.name not in [v["tensor"] for v in results[:23]]:continue
            other=low[t.name]
            e=entry(other) if other.tensor_type.name=="Q2_0" else q2(bf[t.name])
            part(i).unlink();write(part(i),(0,b""),[e],i)
        print("23 selected",score(part(0),"combined23",ref),flush=True)
        held=next(Path("benchmarks").glob("ref-34AA13DC*-4.kld"))
        common[common.index("--chunks")+1]="4"
        print("held-out vs BF16",score(part(0),"combined23-held",held),flush=True)
if __name__=="__main__":main()


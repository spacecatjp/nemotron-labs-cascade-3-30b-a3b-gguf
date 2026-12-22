"""Sample code and documentation from checked out open source repositories. No source is executed."""
import json,sys,random,hashlib,subprocess
from pathlib import Path
from tokenizers import Tokenizer
tok=Tokenizer.from_file(sys.argv[1])
rng=random.Random(13598)
out=Path("imatrix")
php=out/"sources/laravel"
react=out/"sources/react-ja"
ll=Path("llama.cpp")
groups={
 "php":(php,32,["src/Illuminate/"+x+"/**/*.php" for x in ["Database","Routing","Validation","Queue","Http","Support","Foundation"]]+["tests/"+x+"/**/*.php" for x in ["Database","Routing","Validation","Http"]]),
 "tsx":(react,32,["src/components/**/*.tsx"]),
 "python":(ll,26,["tools/server/tests/unit/test_tool*.py","tools/server/tests/unit/test_chat*.py","tools/server/tests/utils.py","tools/server/tests/unit/test_compat_oai_responses.py","tools/server/tests/unit/test_completion.py","examples/llama-eval/agentic_eval.py","examples/llama-eval/llama-server-simulator.py"]),
 "ja":(react,19,["src/content/learn/"+x+".md" for x in ["choosing-the-state-structure","lifecycle-of-reactive-effects","managing-state","responding-to-events","extracting-state-logic-into-a-reducer","synchronizing-with-effects","you-might-not-need-an-effect","reusing-logic-with-custom-hooks"]]),
 "en":(ll,19,["docs/function-calling.md","docs/build.md","tools/server/README.md","docs/development/*.md","docs/multi-gpu.md","tools/server/tests/README.md","CONTRIBUTING.md"])
}
manifest={"revisions":{}, "samples":[]}
for folder in (php,react,ll):
    manifest["revisions"][str(folder)]=subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()
def encode(text):return tok.encode(text,add_special_tokens=False).ids
seen=set()
parts=[]
for key,(folder,quota,patterns) in groups.items():
    pools=[]
    for pat in patterns:
        files=sorted(folder.glob(pat))
        rng.shuffle(files)
        for path in files:
            if path.name.startswith("Icon") or path.name=="gguf_reader.py":continue
            raw=path.read_text(encoding="utf8").strip()
            if raw.startswith("/*"):raw=raw.partition("*/")[2].strip()
            if key=="ja" and not any("あ"<=c<="ん" for c in raw):continue
            ids=encode(raw)
            if len(ids)<240:continue
            choices=list(range(0,len(ids)-239,540))
            rng.shuffle(choices)
            pools.append((path,ids,choices))
    # Round robin among files and prioritize breadth.
    for turn in range(100):
        for path,ids,choices in pools:
            if not choices:continue
            start=choices.pop()
            text=tok.decode(ids[start:start+540],skip_special_tokens=False).strip("�\n ")
            digest=hashlib.sha256(text.encode()).hexdigest()
            if digest in seen:continue
            seen.add(digest)
            parts.append((key,text,dict(group=key,path=path.as_posix(),offset=start,sha256=digest)))
        if sum(len(encode(t)) for k,t,_ in parts if k==key)>quota*560:break
    else:raise ValueError(key)
    chosen=[item for item in parts if item[0]==key]
    rng.shuffle(chosen)
    total=0
    parts=[item for item in parts if item[0]!=key]
    for k,text,meta in chosen:
        if total>=quota*512+30:break
        ids=encode(text)
        if len(ids)>quota*512+30-total:
            text=tok.decode(ids[:quota*512+30-total],skip_special_tokens=False).strip("�")
        total+=len(encode(text))
        meta.update(tokens=len(encode(text)),sha256=hashlib.sha256(text.encode()).hexdigest())
        parts.append((k,text,meta))
    print(key,total,len(set(m["path"] for k,t,m in parts if k==key)))
rng.shuffle(parts)
text="\n\n".join(t for k,t,m in parts)
assert len(encode(text))>=65536 and "�" not in text
manifest.update(tokens=len(encode(text)),sha256=hashlib.sha256(text.encode()).hexdigest(),samples=[m for k,t,m in parts])
print(manifest["tokens"],manifest["sha256"],manifest["revisions"])
for name,content in [("coding.txt",text),("coding.json",json.dumps(manifest,indent=2,ensure_ascii=False))]:
    dest=out/name
    if dest.exists() and dest.read_bytes()==content.encode():continue
    with dest.open("x",encoding="utf8",newline="\n") as f:f.write(content)

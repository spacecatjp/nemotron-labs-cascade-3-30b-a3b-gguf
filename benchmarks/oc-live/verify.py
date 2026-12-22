"""Run only the designated repository modules inside disposable WASI instances."""
import sys,os
sys.stdout.reconfigure(encoding='utf8')
from pathlib import Path
d=Path(__file__).resolve().parent.parent/'oc-eval'
sys.path.insert(0,str(d/'deps'))
import wasmtime as w
src=Path.cwd()/'src'
files=['labels','shipping','orders','report']
tests={
'generate':"""from labels import make_label
for value,expected in [('  Red__Tea - box  ','red-tea-box'),('  ','--'),('A!B / 42','a-b-42'),('__Go__','go'),('A_9.X','a-9-x'),('白茶Blue','blue'),('...','--'),('Tea','tea')]:
    if expected=='--': expected=''
    assert make_label(value)==expected,(value,expected)
""",
'bug':"""from shipping import fee
for v,expected in [(0,800),(1,800),(4999,800),(5000,0),(5001,0),(99999,0)]:
    assert fee(v)==expected,(v,expected)
try:fee(-1)
except ValueError:pass
else:raise AssertionError('reject negative')
""",
'multi':"""from orders import active_total
from report import summarize
for rows,expected in [([],0),([{'status':'paid','amount':12},{'status':'cancelled','amount':95},{'status':'shipped','amount':25}],37),([{'status':'pending','amount':33}],33),([{'status':'cancelled','amount':0}],0)]:
    snapshot=[r.copy() for r in rows]
    assert active_total(rows)==expected
    assert summarize(rows)=={'count':len(rows),'active_total':expected}
    assert snapshot==rows
"""}
if '--extended' in sys.argv:
    tests['generate']+="""
for value,expected in [('AKB','a-b'),('İ',''),('TeA１２３X','tea-x'),('🫖A_B','a-b')]:
    assert make_label(value)==expected,(value,expected,make_label(value))
"""
cfg=w.Config();cfg.consume_fuel=True
e=w.Engine(cfg);mod=w.Module.from_file(e,str(d/'wasi/python.wasm'))
l=w.Linker(e);l.define_wasi()
def run(tag):
    code='import sys,types\n'
    for name in dict(generate=files[:1],bug=files[1:2],multi=files[2:])[tag]:
        path=src/(name+'.py')
        if not path.is_file():print('Missing',path.name);return False
        if path.resolve().parent!=src or path.stat().st_size>20000:return False
        code+=f"m=types.ModuleType('{name}');sys.modules['{name}']=m;exec({path.read_text(encoding='utf-8-sig')!r},m.__dict__)\n"
    code+=tests[tag]+"\nprint('PASS_"+tag+"')"
    c=w.WasiConfig();c.argv=['/python.wasm','-B','-S','-c',code];c.env=[('PYTHONHOME','/')]
    c.preopen_dir(str(d/'wasi/lib'),'/lib',False)
    output=bytearray()
    def cb(b):output.extend(b[:max(0,4096-len(output))]);return len(b)
    c.stderr_custom=cb;c.stdout_custom=cb
    with w.Store(e) as s:
        s.set_fuel(6000000000);s.set_limits(memory_size=96000000);s.set_wasi(c)
        try:l.instantiate(s,mod).exports(s)['_start'](s)
        except w.ExitTrap as exc:
            if exc.code!=0:print('failed',tag,exc.code,output.decode(errors='replace')[-450:]);return False
        except w.Trap as exc:print(str(exc)[-160:]);return False
    ok=output.strip().endswith(('PASS_'+tag).encode())
    print(tag,'PASS' if ok else 'FAIL')
    return ok
results=[run(k) for k in tests if sys.argv[1] in ('all',k)]
sys.exit(0 if results and all(results) else 1)


from pathlib import Path
import sys,json,runpy,re,time,ast
runner=runpy.run_path('scripts/oc-run.py')
d=runner['d']
tasks=runner['problems']()
import wasmtime as w
cfg=w.Config()
cfg.consume_fuel=True
engine=w.Engine(cfg)
module=w.Module.from_file(engine,str(d/'wasi/python.wasm'))
link=w.Linker(engine)
link.define_wasi()
def check(code,fuel=6_000_000_000):
    stdout=bytearray();stderr=bytearray()
    def capture(buf):
        def cb(data):
            buf.extend(data[:max(0,3000-len(buf))])
            return len(data)
        return cb
    c=w.WasiConfig()
    c.argv=['/python.wasm','-B','-S','-c',code+'\nprint("TESTS_FINISHED_7419")']
    c.env=[('PYTHONHOME','/'),('PYTHONHASHSEED','1')]
    c.preopen_dir(str((d/'wasi/lib').resolve()),'/lib',False)
    c.stdout_custom=capture(stdout);c.stderr_custom=capture(stderr)
    with w.Store(engine) as store:
        store.set_wasi(c)
        store.set_limits(memory_size=128*1024**2)
        store.set_fuel(fuel)
        try:
            inst=link.instantiate(store,module)
            inst.exports(store)['_start'](store)
        except w.ExitTrap as e:
            if e.code!=0:return 'error',stderr.decode(errors='replace')[-450:]
        except w.Trap as e:return 'trap',str(e)[-160:]
        if stdout.strip().endswith(b'TESTS_FINISHED_7419'):return 'pass',''
        return 'incomplete',stderr.decode(errors='replace')[-200:]
def grade(k,src):
    r=tasks[k]
    tests=r['test']+('\ncheck('+r['entry_point']+')' if k.startswith('gen') else '')
    return check(src+'\n\n'+tests,60_000_000_000 if k.endswith('-75') else 6_000_000_000)
def extract(text,r):
    parts=re.findall(r'\x60{3}(?:python3?|py)?[ \t]*\r?\n(.*?)\x60{3}',text,re.S|re.I)
    src=parts[0] if parts else text.strip()
    if not re.search(r'(?m)^def\s+'+re.escape(r['entry_point'])+r'\s*\(',src):return ''
    return src
def process(mode):
    if mode=='smoke':
        print(check('import sys,math,typing;assert 2==2'),check('assert 1==0'));return
    results=[]
    for k,r in tasks.items():
        if mode=='reference':src=r['prompt']+r['canonical_solution']
        elif mode=='buggy':
            if k.startswith('gen'):continue
            src=r['prompt']+r['buggy_solution']
        else:
            f=d/('long' if mode.startswith('long-') else 'code')/mode.removeprefix('long-')/(k+'.json')
            if not f.exists():continue
            data=json.loads(f.read_text(encoding='utf8'))
            src=extract(data['text'],r)
        status,error=grade(k,src) if src else ('no_code','')
        results.append(dict(id=k,status=status,error=error))
        if mode=='reference' and status!='pass':print(k,error[:180],flush=True)
    (d/(mode+'-grade.json')).write_text(json.dumps(results,indent=1))
    from collections import Counter
    print(mode,Counter((x['id'].split('-')[0],x['status']) for x in results),flush=True)
for mode in sys.argv[1:]:process(mode)

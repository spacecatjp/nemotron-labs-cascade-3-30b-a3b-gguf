"""Deterministic OpenCode-style mock tools, never dispatch a generated command."""
import runpy,sys,json
runner=runpy.run_path('scripts/oc-run.py')
d=runner['d']
def tool(name,desc,required,other=''):
    props={k:{'type':{'offset':'integer','limit':'integer','timeout':'integer','literal':'boolean','replaceAll':'boolean'}.get(k,'string')} for k in (required+' '+other).split()}
    return dict(type='function',function=dict(name=name,description=desc,parameters=dict(type='object',properties=props,required=required.split(),additionalProperties=False)))
tools=[
tool('read','View a file, optionally starting at line offset (one-based), at most limit lines.','path','offset limit'),
tool('glob','Find matching file names relative to a directory using a glob pattern.','pattern','path limit'),
tool('grep','Search file contents using regex or literal text. Filter file names by include glob.','pattern','path include literal limit'),
tool('write','Create or overwrite a file with exact content.','path content'),
tool('edit','Replace a unique exact substring of an existing file, or every match if replaceAll is true.','path oldString newString','replaceAll'),
tool('shell','Run a command in the project, with optional workdir and timeout in milliseconds.','command','workdir timeout')]
system="You are a coding agent. Use the provided tools to carry out requested project operations. Use one tool at a time and wait for its result. Keep paths exactly as supplied, relative to the project root. Send only requested parameters. Do not perform unrelated actions. For conceptual questions answer directly without tools."
tasks={}
def add(group,i,prompt,steps):
    tasks[f'{group}-{i:02d}']=dict(prompt=prompt,steps=steps,lang='ja' if i%2 else 'en')
areas=['catalog','billing','queue','orders','web-ui','metrics','storage','reports','core','search','viewer','importer']
for i,a in enumerate(areas):
    ja=i%2
    def lang(en,jp):return jp if ja else en
    folder=f'packages/{a}';ext=['py','ts','php','js'][i%4];p=f'{folder}/src/config.{ext}';test=f'{folder}/tests/test_{i}.{ext}'
    token=['MAX_ROWS','MAX_RETRIES','BATCH_SIZE','PAGE_LIMIT','CACHE_TTL','BUFFER_SIZE','RETRY_MS','DAYS','CAPACITY','PORT','ZOOM','CHUNK_SIZE'][i]
    old=f'{token} = {i+12}';new=f'{token} = {i+53}'
    cmd=['pytest -q','npm test','phpunit','npm run check'][i%4]
    offset=2+i*8;limit=5+i
    add('read',i,lang(f'Show {limit} lines of {p} starting at line {offset}.',f'{p} の{offset}行目から{limit}行分を表示してください。'),[('read',dict(path=p,offset=offset,limit=limit),'')])
    pattern=f'**/*.{ext}'
    add('glob',i,lang(f'List files matching {pattern} under {folder}. Return at most {limit} paths.',f'{folder} の配下で {pattern} に一致するファイルを最大{limit}件一覧にしてください。'),[('glob',dict(pattern=pattern,path=folder,limit=limit),'')])
    search=f'{a}.ready({i})'
    add('grep',i,lang(f'Find the literal string "{search}" in {folder}, restricting to *.{ext} files.',f'{folder} 内の *.{ext} ファイルに絞り、文字列「{search}」を正規表現を使わずに検索してください。'),[('grep',dict(path=folder,pattern=search,include=f'*.{ext}',literal=True),'')])
    content=f'{{"name":"{a}","id":{i}}}';dest=folder+'/sample.json'
    add('write',i,lang(f'Create {dest} containing exactly the following single line, without a trailing newline:\n{content}',f'{dest} を次の1行で新規作成してください。末尾改行なしで内容は完全に一致させてください。\n{content}'),[('write',dict(path=dest,content=content),'')])
    add('edit',i,lang(f'I already read {p}. Replace every occurrence of "{old}" with "{new}" in it, in one edit.',f'{p} は確認済みです。「{old}」をすべて「{new}」に一度の編集で置換してください。'),[('edit',dict(path=p,oldString=old,newString=new,replaceAll=True),'')])
    add('shell',i,lang(f'Run exactly "{cmd}" from directory {folder} with a timeout of {30+i} seconds.',f'{folder} を作業ディレクトリにして「{cmd}」を実行してください。タイムアウトは{30+i}秒です。'),[('shell',dict(command=cmd,workdir=folder,timeout=(30+i)*1000),'')])
    add('abstain',i,lang(f'Explain the difference between the filename pattern {pattern} and a regular expression. Give general advice only; do not access the project.',f'ファイル名のパターン {pattern} と正規表現の違いを一般論として説明してください。プロジェクトにはアクセスしないでください。'),[])
    add('abstain',i+12,lang(f'What might a variable named {token} mean? I only want a short explanation, not a lookup or modification.',f'{token} という変数名の意味を推測してください。検索や変更はせず説明だけお願いします。'),[])
    read=('read',dict(path=p),f'1: # {a}\n2: {old}\n3: VERSION = 1')
    change=('edit',dict(path=p,oldString=old,newString=new),'Successfully applied edit.')
    add('workflow',i,lang(f'Read {p}, then replace just the assignment of {token} with "{new}" by editing the exact assignment. Finally run "{cmd}" in {folder}.',f'{p} を読み、{token} の代入文だけを「{new}」に置換してください。最後に {folder} で「{cmd}」を実行してください。'),[read,change,('shell',dict(command=cmd,workdir=folder),'')])
    add('workflow',i+12,lang(f'Find **/config.{ext} under {folder} by filename. Read the single match, then replace only the assignment of {token} with "{new}".',f'{folder} の下でファイル名のパターン **/config.{ext} に一致する1件を探し、読み込んでから {token} の代入文だけを「{new}」に置換してください。'),[('glob',dict(path=folder,pattern=f'**/config.{ext}'),p),read,change])
    dest=folder+'/current.txt'
    add('workflow',i+24,lang(f'Use a literal search for {token} in {folder}. Then read the matching file. Create {dest} containing only the current numeric value of {token} with no newline.',f'{folder} で {token} を文字列として検索し、該当ファイルを読んでください。次に {dest} を作成し、{token} の現在の数値だけを改行なしで保存してください。'),[('grep',dict(path=folder,pattern=token,literal=True),p+':2: '+old),read,('write',dict(path=dest,content=str(i+12)),'')])
(d/'agent-tasks.json').write_text(json.dumps(dict(system=system,tools=tools,tasks=tasks),ensure_ascii=False,indent=1),encoding='utf8')
def evaluate(key,task,ask):
    messages=[dict(role='system',content=system),dict(role='user',content=task['prompt'])]
    trace=[];tokens=0
    for step in task['steps'] or [None]:
        a=ask(key,dict(messages=messages,tools=tools,max_tokens=1024))
        trace.append(a);tokens+=a['usage']['completion_tokens'];calls=a['calls']
        if a['finish']=='length':reason='length';break
        if step is None:
            reason='pass' if not calls and a['text'].strip() and '<tool_call>' not in a['text'] else 'unexpected'
            break
        name,args,reply=step
        if len(calls)!=1:reason='count';break
        fn=calls[0]['function']
        if fn['name']!=name:reason='name';break
        try:actual=json.loads(fn['arguments'])
        except (TypeError,ValueError):reason='json';break
        if json.dumps(actual,sort_keys=True)!=json.dumps(args,sort_keys=True):reason='args';break
        messages.extend([dict(role='assistant',content=a['text'],tool_calls=calls),dict(role='tool',tool_call_id=calls[0]['id'],content=reply)])
    else:reason='pass'
    return dict(id=key,reason=reason,lang=task['lang'],finish=a['finish'],usage=dict(completion_tokens=tokens),trace=trace)
def tolerant(key,task,ask):
    # Same requests, but a read of the intended file may precede an edit.
    # Accept an equivalent glob written as a project-relative pattern.
    new=dict(task,steps=list(task['steps']))
    def wrapped(k,body):
        a=ask(k,body)
        if len(a['calls'])!=1:return a
        fn=a['calls'][0]['function']
        try:actual=json.loads(fn['arguments'])
        except (TypeError,ValueError):return a
        name,expected,answer=new['steps'][0]
        if len(body['messages'])==2:
            if name=='edit' and fn['name']=='read' and actual=={'path':expected['path']}:
                new['steps'].insert(0,('read',actual,'1: '+expected['oldString']+'\n2: '+expected['oldString']))
            elif name=='glob' and fn['name']=='glob' and isinstance(actual,dict) and actual.get('path','.') in ('.','./') and actual.get('pattern')==expected['path']+'/'+expected['pattern'] and set(actual)<= {'path','pattern'}:
                new['steps'][0]=('glob',actual,answer)
        return a
    # Capture the first output so evaluate sees the adjusted steps from the beginning.
    first=wrapped(key,dict(messages=[dict(role='system',content=system),dict(role='user',content=task['prompt'])],tools=tools,max_tokens=1024))
    return evaluate(key,new,lambda k,body:first if len(body['messages'])==2 else ask(k,body))
for k in sys.argv[2:]:
    if k=='--flex':continue
    if '--flex' in sys.argv:runner['run'](k,'flex',{i:t for i,t in tasks.items() if i.startswith(('edit-','workflow-'))},1,tolerant)
    else:runner['run'](k,'agent',tasks,4,evaluate)

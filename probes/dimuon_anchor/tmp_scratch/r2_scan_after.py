from pathlib import Path
import re, ast, io, tokenize
root=Path('.')
pats=[('otus_rebirth',re.compile('otus_rebirth',re.I)),('AhrixMarin',re.compile('AhrixMarin',re.I)),('C_backslash',re.compile(r'C:\\')),('C_slash',re.compile(r'C:/')),('home',re.compile(r'/home/')),('sessions',re.compile(r'/sessions/')),('Desktop',re.compile(r'Desktop'))]
texts={'.py','.tex','.md','.txt','.yaml','.yml','.json','.csv','.log','.sh','.bat','.ps1','.cfg','.ini','.toml'}

def docstrings(text):
    out=set(); t=text.lstrip('\ufeff')
    try: tree=ast.parse(t)
    except Exception: return out
    for node in ast.walk(tree):
        if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
            b=getattr(node,'body',[])
            if b and isinstance(b[0],ast.Expr) and isinstance(b[0].value,ast.Constant) and isinstance(b[0].value.value,str):
                e=b[0]
                for ln in range(e.lineno,getattr(e,'end_lineno',e.lineno)+1): out.add(ln)
    return out

def comments(text):
    out=set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text.lstrip('\ufeff')).readline):
            if tok.type==tokenize.COMMENT:
                for ln in range(tok.start[0],tok.end[0]+1): out.add(ln)
    except Exception: pass
    return out

cnt={}; rows=[]
for p in Path('code').rglob('*'):
    if not p.is_file() or p.suffix.lower() not in texts: continue
    try: t=p.read_text(encoding='utf-8',errors='ignore')
    except Exception: continue
    dl=docstrings(t) if p.suffix.lower()=='.py' else set()
    cl=comments(t) if p.suffix.lower()=='.py' else set()
    for i,line in enumerate(t.splitlines(),1):
        hs=[n for n,rx in pats if rx.search(line)]
        if not hs: continue
        cat='b' if (p.suffix.lower()!='.py' or i in cl or i in dl) else 'a'
        cnt[cat]=cnt.get(cat,0)+len(hs)
        if cat=='a': rows.append((p.as_posix(),i,line.strip()[:160]))
print(cnt)
for r in rows: print(r)

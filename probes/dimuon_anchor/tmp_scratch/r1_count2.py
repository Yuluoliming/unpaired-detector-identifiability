from pathlib import Path
import re, ast, io, tokenize
root=Path('.')
pats=[('otus_rebirth',re.compile('otus_rebirth',re.I)),('AhrixMarin',re.compile('AhrixMarin',re.I)),('C_backslash',re.compile(r'C:\\')),('C_slash',re.compile(r'C:/')),('home',re.compile(r'/home/')),('sessions',re.compile(r'/sessions/')),('Desktop',re.compile(r'Desktop'))]
texts={'.py','.tex','.md','.txt','.yaml','.yml','.json','.csv','.log','.sh','.bat','.ps1','.cfg','.ini','.toml'}

def docstring_lines(text):
    out=set()
    try: tree=ast.parse(text)
    except Exception: return out
    for node in ast.walk(tree):
        if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
            body=getattr(node,'body',[])
            if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):
                e=body[0]
                for ln in range(e.lineno, getattr(e,'end_lineno',e.lineno)+1): out.add(ln)
    return out

def comment_lines(text):
    out=set()
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type==tokenize.COMMENT:
                for ln in range(tok.start[0],tok.end[0]+1): out.add(ln)
    except Exception: pass
    return out

counts={}; rows=0
for base in ['code','tools','tmp','paper']:
    bp=root/base
    if not bp.exists():
        counts[(base,'MISSING','')]=1
        continue
    for p in bp.rglob('*'):
        if not p.is_file(): continue
        if p.suffix.lower() not in texts: continue
        try: text=p.read_text(encoding='utf-8',errors='ignore')
        except Exception: continue
        dl=docstring_lines(text) if p.suffix.lower()=='.py' else set()
        cl=comment_lines(text) if p.suffix.lower()=='.py' else set()
        for i,line in enumerate(text.splitlines(),1):
            hits=[name for name,rx in pats if rx.search(line)]
            if not hits or not line.strip(): continue
            if base in ('code','tools','paper'):
                if p.suffix.lower()=='.py':
                    cat='b' if (i in cl or i in dl) else 'a'
                else: cat='b'
                scope='release_code' if base in ('code','tools') else 'paper_text'
            else:
                if p.suffix.lower()=='.py':
                    cat='b' if (i in cl or i in dl) else 'a'; scope='scratch'
                elif p.suffix.lower() in ('.md','.tex'):
                    cat='b'; scope='scratch'
                else:
                    cat='c'; scope='scratch'
            for h in hits:
                counts[(base,p.suffix.lower(),cat)]=counts.get((base,p.suffix.lower(),cat),0)+1
                rows+=1
print('rows',rows)
for k in sorted(counts): print(k,counts[k])

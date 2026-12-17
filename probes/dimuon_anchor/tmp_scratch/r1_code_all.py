from pathlib import Path
import re, ast, io, tokenize
root=Path('.')
pats=[('otus_rebirth',re.compile('otus_rebirth',re.I)),('AhrixMarin',re.compile('AhrixMarin',re.I)),('C_backslash',re.compile(r'C:\\')),('C_slash',re.compile(r'C:/')),('home',re.compile(r'/home/')),('sessions',re.compile(r'/sessions/')),('Desktop',re.compile(r'Desktop'))]
texts={'.py','.tex','.md','.txt','.yaml','.yml','.json','.csv','.log','.sh','.bat','.ps1'}

def docstring_lines(text):
    out=set(); t=text.lstrip('\ufeff')
    try: tree=ast.parse(t)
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
        for tok in tokenize.generate_tokens(io.StringIO(text.lstrip('\ufeff')).readline):
            if tok.type==tokenize.COMMENT:
                for ln in range(tok.start[0],tok.end[0]+1): out.add(ln)
    except Exception: pass
    return out

for base in ['code']:
    for p in sorted((root/base).rglob('*')):
        if not p.is_file() or p.suffix.lower()!='.py': continue
        try: text=p.read_text(encoding='utf-8',errors='ignore')
        except Exception: continue
        dl=docstring_lines(text); cl=comment_lines(text)
        for i,line in enumerate(text.splitlines(),1):
            hits=[name for name,rx in pats if rx.search(line)]
            if not hits or not line.strip(): continue
            cat='b' if (i in cl or i in dl) else 'a'
            print(cat, f'{p.as_posix()}:{i}:{line.strip()[:160]}')

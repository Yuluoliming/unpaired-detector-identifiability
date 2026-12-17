from pathlib import Path
import re, ast, io, tokenize, csv
root=Path('.')
pats=[('otus_rebirth',re.compile('otus_rebirth',re.I)),('AhrixMarin',re.compile('AhrixMarin',re.I)),('C_backslash',re.compile(r'C:\\')),('C_slash',re.compile(r'C:/')),('home',re.compile(r'/home/')),('sessions',re.compile(r'/sessions/')),('Desktop',re.compile(r'Desktop'))]
texts={'.py','.tex','.md','.txt','.yaml','.yml','.json','.csv','.log','.sh','.bat','.ps1','.cfg','.ini','.toml'}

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

rows=[]
for base in ['code','tools','tmp','paper']:
    bp=root/base
    if not bp.exists():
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
            s=p.as_posix()
            if base in ('code','tools'):
                cat='b' if (p.suffix.lower()=='.py' and (i in cl or i in dl)) else ('a' if p.suffix.lower()=='.py' else 'b')
                scope='release_code'
                action='refactor' if cat=='a' else 'none'
            elif base=='paper':
                if p.suffix.lower()=='.log':
                    cat='c'; scope='paper_build_log'; action='preserve_history'
                else:
                    cat='b'; scope='paper_text'; action='none'
            else:
                if p.suffix.lower()=='.py':
                    cat='b' if (i in cl or i in dl) else 'a'
                    scope='scratch'
                    action='preserve_scratch' if cat=='a' else 'none'
                elif p.suffix.lower() in ('.md','.tex'):
                    cat='b'; scope='scratch'; action='none'
                else:
                    cat='c'; scope='scratch'; action='preserve_history'
            ctx=' '.join(line.strip().split())[:240]
            for h in hits:
                rows.append((s,i,h,cat,scope,ctx,action))

rows.sort(key=lambda r:(r[0],r[1],r[2]))
out=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/release/hardcoded_paths.csv')
out.parent.mkdir(parents=True,exist_ok=True)
with out.open('w',encoding='utf-8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['file','line','pattern','category','scope','context','r2_action'])
    w.writerows(rows)
print('rows',len(rows))
from collections import Counter
c=Counter((r[0].split('/')[0],r[3],r[4]) for r in rows)
for k in sorted(c): print(k,c[k])
print('files',len(set(r[0] for r in rows)))

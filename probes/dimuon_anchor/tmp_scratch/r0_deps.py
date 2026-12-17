from __future__ import annotations
import ast, os, sys
from pathlib import Path
ROOT=Path(".").resolve()
CODE=ROOT/"code"
seeds=[
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/make_pairs.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py",
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_hist.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rerun_same_estimator.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/baseline_benchmark.py",
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/family_hist_benchmark.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/paired_bootstrap_table1.py",
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/analytic_jacobian.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_common_mode.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/best_subsets.py",
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/anchor_scaling.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/seed40_covariance_19cell.py",
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response_v26.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_fisher_analytic.py",
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_anchor_scaling_analytic.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py",
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_benchmark_table.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_closure_table.py",
"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tables/make_tables_round5.py","C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py",
]
seen=set(); stack=list(seeds); missing=[]; edges={}
def modpath(mod):
    p=mod.replace(".",os.sep)
    for cand in (CODE/(p+".py"), CODE/p/"__init__.py"):
        if cand.exists(): return str(cand.relative_to(ROOT)).replace("\\","/")
    return None
while stack:
    rel=stack.pop()
    if rel in seen: continue
    p=ROOT/rel
    if not p.exists(): missing.append(rel); continue
    seen.add(rel); edges[rel]=[]
    tree=ast.parse(p.read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        mods=[]
        if isinstance(node,ast.Import):
            mods=[a.name for a in node.names]
        elif isinstance(node,ast.ImportFrom):
            if node.level:
                base=Path(rel).parent
                for _ in range(node.level-1): base=base.parent
                mod=(str(base).replace("\\",".")+"."+(node.module or "")).strip(".")
            else: mod=node.module or ""
            mods=[mod]+[mod+"."+a.name for a in node.names]
        for m in mods:
            mp=modpath(m)
            if mp:
                edges[rel].append(mp)
                if mp not in seen: stack.append(mp)
print("N",len(seen),"MISSING",missing)
for s in sorted(seen):
    print(s)
print("--- edges")
for s in sorted(edges):
    print(s,"->",", ".join(sorted(set(edges[s]))))
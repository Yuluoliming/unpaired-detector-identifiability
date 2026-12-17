
import importlib.util, os, pathlib
spec = importlib.util.spec_from_file_location("tm", r"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/tests/test_tables_match_manuscript.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
man = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
for label,(name,n,cols) in m.TABLES_SPEC.items():
    try:
        prows = m._paper_rows(man,label)
        print(label, "paper rows", len(prows), [len(r) for r in prows])
        for r in prows[:2]:
            print("  ", m._numbers(r[0]), [m._numbers(r[c]) for c in cols])
    except Exception as e:
        print(label, "ERR", type(e).__name__, e)


import importlib.util, os, pathlib
spec = importlib.util.spec_from_file_location("tm", r"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/tests/test_tables_match_manuscript.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
man = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
tables = pathlib.Path(os.environ["TEMP"])/"f3_stage06"/"C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/tables"
for label,(name,n,cols) in list(m.TABLES_SPEC.items())[:2]:
    try:
        m._check_numeric_rows(label, m._paper_rows(man,label), m._tabular_rows((tables/name).read_text(encoding="utf-8")), n, cols)
        print(label,"OK")
    except AssertionError as e:
        print(label,"DIFF:",e)

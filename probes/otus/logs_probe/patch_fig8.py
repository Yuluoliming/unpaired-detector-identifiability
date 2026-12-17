from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
old = """def figure_cms_unfolding() -> None:
    data = load("unfolding_cms")
    if data is None:
        return"""
new = """def figure_cms_unfolding() -> None:
    path = bc.REPO_ROOT / "outputs" / "cms_Joint" / "unfolding_cms" / "results.json"
    if not path.exists():
        print("[skip] unfolding_cms: no results.json yet")
        return
    data = json.loads(path.read_text(encoding="utf-8"))"""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("fig8 loader patched")

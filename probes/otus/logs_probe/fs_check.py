from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/figures/fig7_structured_scale.png")
print("exists", p.exists(), "size", p.stat().st_size if p.exists() else None)
try:
    with open(p, "r+b") as h:
        print("open r+b ok")
except Exception as e:
    print("r+b failed:", repr(e))
try:
    q = p.with_name("fig7_test.png")
    with open(q, "w+b") as h:
        h.write(b"x")
    print("new file write ok", q)
    q.unlink()
except Exception as e:
    print("new write failed:", repr(e))

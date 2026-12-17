import io, sys
p = r"C:/Users/AhrixMarin/Desktop/otus_program/src/otus_fastsim/closure/keyedchain.py"
src = io.open(p, encoding="utf-8").read()
i = src.index("def run_chain(")
body = io.open(r"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/rt3_runchain_body.txt", encoding="utf-8").read()
io.open(p, "w", encoding="utf-8", newline="\n").write(src[:i] + body)
print("spliced at", i, "new size", len(src[:i]) + len(body))

import io, pathlib, re, sys
p = pathlib.Path(r"C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/tools/g2_eval.py")
text = p.read_text(encoding="utf-8")
section = pathlib.Path(r"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/decision_section.py.txt").read_text(encoding="utf-8")

start = text.index("def _cut_block(obj")
end_marker = "# --------------------------------------------------------------------------\n# CLI"
end = text.index(end_marker, start)
new = text[:start] + section + text[end:]
p.write_text(new, encoding="utf-8")
print("spliced", start, end, "->", len(new))

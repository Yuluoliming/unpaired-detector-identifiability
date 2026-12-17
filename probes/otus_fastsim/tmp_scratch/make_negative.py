
from pathlib import Path
tex = Path("C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/unit/fixtures/paper_snippet.tex").read_text(encoding="utf-8")
mp = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/paper_numbers/number_map.yaml").read_text(encoding="utf-8")
tex_bad = tex.replace("$-0.135$", "$-0.140$")
mp_bad = mp.replace('text: "-0.135"', 'text: "-0.140"').replace("$-0.135$", "$-0.140$")
Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/negative_paper.tex").write_text(tex_bad, encoding="utf-8")
Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/tmp_scratch/negative_map.yaml").write_text(mp_bad, encoding="utf-8")
print("wrote negative fixtures")

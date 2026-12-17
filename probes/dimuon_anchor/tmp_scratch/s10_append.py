from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md")
s=p.read_text(encoding="utf-8")
assert s.count("| S10 | TODO |")==1
s=s.replace("| S10 | TODO |","| S10 | DONE |")
b=Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s10_block.md").read_text(encoding="utf-8").rstrip()+"\n"
if not s.endswith("\n"): s+="\n"
p.write_text(s+"\n"+b,encoding="utf-8")
print("ok",len(s)+len(b)+2)

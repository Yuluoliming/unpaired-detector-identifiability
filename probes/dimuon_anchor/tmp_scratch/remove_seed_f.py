import yaml, shutil
from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml")
shutil.copyfile("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result_seed_f_mismatch.json")
shutil.copyfile("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_report.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_report_seed_f_mismatch.md")
d=yaml.safe_load(p.read_text(encoding="utf-8"))
d["quantities"].pop("seed_f_wrong",None)
d["occurrences"]=[o for o in d["occurrences"] if o["quantity"]!="seed_f_wrong"]
p.write_text(yaml.safe_dump(d,sort_keys=False,allow_unicode=True,width=200),encoding="utf-8")
print("removed seed_f_wrong; quantities",len(d["quantities"]),"occurrences",len(d["occurrences"]))

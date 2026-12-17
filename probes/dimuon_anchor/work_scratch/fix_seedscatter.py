import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/seed_scatter.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    data[name]={(r["region"],r["ieta"],r["ipt"]):r["ratio"]
                for reg in ("jpsi","psi2s","ups1s")
                for r in d["regions"].get(reg,{}).get("rows",[])}''',
'''    data[name]={(reg, r["ieta"], r["ipt"]): r["ratio"]
                for reg in ("jpsi","psi2s","ups1s")
                for r in d["regions"].get(reg,{}).get("rows",[])}''')
p.write_text(s, encoding="utf-8", newline="\n")
print("region key fixed")

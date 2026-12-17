import json,sys
sys.stdout.reconfigure(encoding="utf-8")
p=r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\L8_fsroff_world.json"
d=json.load(open(p,encoding="utf-8"))
print(json.dumps(d.get("states",{}).get("jpsi",{}), ensure_ascii=False, indent=1)[:6000])

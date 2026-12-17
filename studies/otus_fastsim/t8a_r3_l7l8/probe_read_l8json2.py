import sys, json
sys.stdout.reconfigure(encoding="utf-8")
j=json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\L8_fsroff_world.json",encoding="utf-8"))
print(json.dumps(j["settings"],indent=1)[:1200])
print(json.dumps(j["inputs"],indent=1)[:900])
print("deviations:",json.dumps(j["deviations"],indent=1)[:800])

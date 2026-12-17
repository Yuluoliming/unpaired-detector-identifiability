import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
j=json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r3\L8_fsroff_world.json",encoding="utf-8"))
print("top keys:",list(j.keys()))
st=j["states"]["jpsi"]
print("state keys:",list(st.keys()))
for name,arm in st["arms"].items():
    print(name,"keys",list(arm.keys()))
    print("  E", arm.get("E"))
    print("  world", arm.get("world"))
    print("  pseudo", arm.get("pseudo"))
    print("  n_entries_O/E", arm.get("n_entries_O"), arm.get("n_entries_E"), "sumw", arm.get("sumw_O"), arm.get("sumw_E"))

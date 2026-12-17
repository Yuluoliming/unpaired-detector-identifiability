import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json", encoding="utf-8"))
print("top:", list(d.keys())[:20])
for k in list(d.keys()):
    if isinstance(d[k], dict):
        print("==", k, list(d[k].keys())[:10])
# look for a region entry
for reg in ("jpsi","psi2s","ups1s","z"):
    for cand in ("regions","resonances","states"):
        if cand in d and reg in d[cand]:
            r = d[cand][reg]
            print("region", reg, "keys", list(r.keys())[:14])
            break

import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json", encoding="utf-8"))
for name in ("jpsi","upsilon1s"):
    s = d["samples"][name]
    print("="*25, name)
    for arm in ("pair_gauss","pair_mse","pair_mse_plain","pair_gauss_shuffled"):
        a = s["arms"][arm]
        for budget in a:
            blk = a[budget]
            keys = list(blk.keys())
            print(arm, budget, "keys:", keys[:12])
            break
        break

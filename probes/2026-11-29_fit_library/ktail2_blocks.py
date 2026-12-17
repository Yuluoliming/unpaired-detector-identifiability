import json, os, sys
import numpy as np
sys.path.insert(0, ".")
import kbase as KB
KF = KB.KF
kb = json.load(open("kbase.json")); kt = json.load(open("ktail2.json"))
x2 = np.array(kb["par"]); x1 = np.array(kb["par_pass1"])
ctx = {r: KB.setup(r) for r in KB.RES}; ctx["sd"] = KB.sd_of(x1, ctx); KB.refreeze(np.array(kb["par_start"]), ctx)
NB = {r: len(ctx[r]["recs"][0]["dc"]) for r in KB.RES}
NAMES = list(KF.NAMES)
out = {"chi2_baseline_frozen": kt["chi2_baseline_frozen"], "runs": {}}
for name, rec in kt["runs"].items():
    x = np.array(rec["par"])
    res_blocks = {}
    i = 0
    r = KB.r_of(x, ctx)

    i = 0
    tot = 0.0
    for res in KB.RES:
        ncell = len(KF.CELLS[res]); nb = NB[res]
        per = ncell * (nb + 5) + 12 + ncell
        rr = r[i:i + per]; i += per
        j = 0; blk = {}
        ctrl = win = tailrow = pri = dl = 0.0
        wmean = {}
        for c in KF.CELLS[res]:
            ctrl += float(rr[j:j + nb] @ rr[j:j + nb]); j += nb
            w = rr[j:j + 4]; win += float(w @ w); wmean[c] = float(w[0]); j += 4
            tailrow += float(rr[j] ** 2); j += 1
        pri = float(rr[j:j + 12] @ rr[j:j + 12]); j += 12
        dl = float(rr[j:j + ncell] @ rr[j:j + ncell]); j += ncell
        res_blocks[res] = {"chi2": float(rr @ rr), "nrow": int(per), "ctrl": ctrl, "win": win,
                           "tail_row": tailrow, "prior": pri, "delta": dl,
                           "win_mean_pull": {str(c): round(v, 2) for c, v in wmean.items()}}
        tot += float(rr @ rr)
    out["runs"][name] = {"chi2_total": tot, "by_res": res_blocks}
    print(name, "total %.2f" % tot, {k: {"chi2": round(v["chi2"], 1), "ctrl": round(v["ctrl"], 1),
          "win": round(v["win"], 1), "prior": round(v["prior"], 1), "delta": round(v["delta"], 1)}
          for k, v in res_blocks.items()})
    for k, v in res_blocks.items():
        print("   ", k, "window mean pulls", v["win_mean_pull"])
json.dump(out, open("ktail2_blocks.json", "w"), indent=1)
print("wrote ktail2_blocks.json")

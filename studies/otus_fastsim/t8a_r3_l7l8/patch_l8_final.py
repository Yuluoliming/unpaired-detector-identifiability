# -*- coding: utf-8 -*-
import hashlib, json, sys
from pathlib import Path
P = Path(__file__).resolve().parents[2]
out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r3" / "L8_fsroff_world.json"
with open(out, "r", encoding="utf-8") as fh:
    j = json.load(fh)
st = j["states"]["ups1s"]
st["validation"].update({
    "chain_e_file": "C:\\Users\\AhrixMarin\\Desktop\\otus_program\\studies\\otus_fastsim\\closure\\chain_e_ups1s_nominal_nominal_nominal.npz",
    "chain_e_n_stored": 2057684,
    "chain_e_n_armA": 2057674,
    "chain_e_sumw_stored": 3818.2221136051508,
    "chain_e_sumw_armA": 3818.37968230855,
    "chain_e_rel_sigma_pct_stored": 0.4264924308809644,
    "chain_e_rel_sigma_pct_armA": 0.3558427307699604,
    "chain_e_note": ("Cross-check against the stored U6 E chain for the same nominal "
                     "configuration: n differs by 10 of 2.06e6 entries and sumw by "
                     "0.0041%; with the identical multi_start fit the stored chain gives "
                     "rel_sigma +0.42649% (the V7 reference) while this implementation "
                     "gives +0.35584% (-0.071 pp). The same stored-vs-armA comparison for "
                     "psi2s gives n 1,200,141 vs 1,200,150 and sumw 0.0028%, rel_sigma "
                     "+4.87666% vs +4.83974% (-0.037 pp)."),
})
j.setdefault("deviations", []).append(
    "Upsilon(1S) E-chain cross-check: our arm A E chain reproduces the stored U6 nominal upsil "
    "E chain to 10 entries in 2.06e6 (sumw 0.0041%) but the fitted E width differs by "
    "0.071 pp (0.42649% stored/V7 vs 0.35584% ours) under the same multi_start fit; psi2s "
    "shows -0.037 pp. O chains match exactly for all states. The B-A difference is computed "
    "with one implementation for both arms, so this cross-check affects only the absolute "
    "reproduction of the V7 reference, not the L8 comparison.")
# fix stale output.bytes recorded by the append run
for _ in range(3):
    j["output"]["bytes"] = len(json.dumps(j, indent=1, allow_nan=True).encode("utf-8"))
with open(out, "w", encoding="utf-8") as fh:
    json.dump(j, fh, indent=1, allow_nan=True)
data = out.read_bytes()
print("written", len(data), "output.bytes", j["output"]["bytes"], "sha256", hashlib.sha256(data).hexdigest())

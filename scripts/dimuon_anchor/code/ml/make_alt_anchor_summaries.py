"""Build anchor summaries with linear and cubic background and matching hist copies.

The shape targets are read from results/anchoring/summary<SUFFIX>.json, so an
alternative background order is a new summary plus an identical histogram file
named anchor_mass_hists<SUFFIX>.npz.  Only the fitted sigma and mu of each slice
are replaced; the stored counts are unchanged, so the truth mixture is unchanged.
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring"
HIST = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
ORDER = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "anchor_background_order.json"
ETA = [0.0, 0.6, 1.2, 1.8, 2.4]
PT = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]


def cell_index(lo: float, edges: list[float]):
    for i, e in enumerate(edges[:-1]):
        if abs(lo - e) < 1e-9:
            return i
    return None


def main() -> int:
    base = json.loads((ANCH / "summary.json").read_text(encoding="utf-8"))
    order = json.loads(ORDER.read_text(encoding="utf-8"))
    for suffix, key in (("_bglin", "1"), ("_bgcub", "3")):
        rep = json.loads(json.dumps(base))
        changed = 0
        for region, rows in order["regions"].items():
            spec = rep["regions"].get(region)
            if not spec:
                continue
            by_name = {r["slice"]: r for r in rows}
            for s in spec["slices"]:
                ie = cell_index(s["abseta"][0], ETA)
                ip = cell_index(s["apt"][0], PT)
                if ie is None or ip is None:
                    continue
                r = by_name.get(f"eta{ie}_pt{ip}")
                if not r:
                    s["usable"] = False
                    continue
                s["fit"]["sigma"] = r["sigma_MeV"][key] / 1000.0
                s["fit"]["mu"] = r["mu_GeV"][key]
                changed += 1
        out = ANCH / f"summary{suffix}.json"
        out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        shutil.copyfile(HIST, Path(r"D:\otus_program_data\dimuon_anchor\hists") / f"anchor_mass_hists{suffix}.npz")
        print(f"{suffix}: changed {changed} slices -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

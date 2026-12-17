# -*- coding: utf-8 -*-
"""Known answer KN2: the masses of ni_core.py against nt_model.ChainT on the same pairs (probe).

Label: probe; my check (Fable).
ni_model.py writes ni_ka_<line>.npz: up to 200,000 pairs of the first chunk in the format of nj_extract.py (which
ns_step2.Chain2 / fd_forward.Chain3 / nt_model.ChainT read), the field vector x, and the masses ni_core.py gave in
seven configurations.  Here the chain of step two is built on that file and asked for the same seven masses.
Line (written before the first run, 2026-12-04): every configuration, largest |difference| below 1e-10 GeV.
usage: python -B ni_ka.py        (NI_SMOKE=1 reads the smoke files)  -> ni_ka.json
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_network_step2_direction_term"))
sys.stdout.reconfigure(encoding="utf-8")
import nt_model as M  # noqa: E402

TAG = "_smoke" if os.environ.get("NI_SMOKE", "") == "1" else ""
CACHE = "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04"
CONF = {"bare_off": (False, "off", True), "x_off": (True, "off", True), "x_all_split": (True, "all", True), "x_sim_split": (True, "sim", True),
        "x_all_nosplit": (True, "all", False), "bare_all_split": (False, "all", True), "bare_all_nosplit": (False, "all", False)}


def main():
    maps = M.load_map()
    out = {"label": "probe; KN2, ni_core against nt_model.ChainT", "line_GeV": 1e-10, "lines": {}}
    sl = slice(None)
    for line in ("Jpsi", "Z"):
        path = os.path.join(CACHE, "ni_ka_%s%s.npz" % (line, TAG))
        if not os.path.exists(path):
            print("%s: no file %s" % (line, path))
            continue
        z = np.load(path)
        x = torch.as_tensor(z["x"], dtype=M.F64, device=M.DEV)
        ch = M.ChainT(path, maps, "all", True)
        res = {"pairs": int(ch.n)}
        with torch.no_grad():
            for name, (with_x, mode, split) in CONF.items():
                ch.mode = mode
                ch.set_split(split)
                m = ch.mass(ch.gather(x, sl) if with_x else None, sl).cpu().numpy()
                res[name] = float(np.abs(m - z["mine_" + name]).max())
            ch.mode = "all"
            ch.set_split(True)
            moved = float(np.abs(ch.mass(ch.gather(x, sl), sl).cpu().numpy() - z["mine_bare_off"]).max())
        res["largest_shift_of_a_mass_by_fields_and_term_GeV"] = moved
        res["pass"] = bool(max(res[k] for k in CONF) < 1e-10)
        out["lines"][line] = res
        print("%s: %d pairs; largest |difference| [GeV] %s ; the fields and the term move a mass by up to %.3g GeV ; %s"
              % (line, ch.n, " ".join("%s %.1e" % (k, res[k]) for k in CONF), moved, "pass" if res["pass"] else "FAIL"), flush=True)
        del ch
        torch.cuda.empty_cache()
    json.dump(out, open(os.path.join(HERE, "ni_ka%s.json" % TAG), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Field files with the phi-mean of every eta row removed, for USE in predictions (probe; CPU).

The rows the fields are trained on carry one free offset per (eta+, eta-, delta-phi) group, so the part of a field
that does not depend on phi -- E's phi-mean (a mass scale) and O's phi-mean (the d direction) -- is not fixed by
them.  What the solver leaves there is a small leak through the row-to-row variation of the window's response,
held only by the weak prior on the bin averages.  Found on 2026-12-03 in the held-out interpolation: applied as
stored, the Z-only fields move every resonance's peak by about +1.6e-4, and E's overall mean in the stored files is
+1.55e-4 (fine grid) and +1.63e-4 (network).  The absolute scale belongs to the twelve-parameter fit (its a), so a
field is applied only after its phi-mean per eta row has been removed.  This script writes those copies and records
what was removed.
usage: python -B nj_centre_fields.py -> fields_centred/*.npz, nj_centre_fields.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
CHAIN = os.path.join(os.path.dirname(HERE), "2026-12-03_network_chain")
SRC = {"zonly_finegrid": os.path.join(CHAIN, "nc_gn_honest_data.npz"), "zonly_network": os.path.join(CHAIN, "nc_full_data_fields.npz"),
       "joint_finegrid": os.path.join(HERE, "nj_joint_data.npz")}


def main():
    os.makedirs(os.path.join(HERE, "fields_centred"), exist_ok=True)
    rep = {}
    for name, path in SRC.items():
        if not os.path.exists(path):
            print("%-15s not there yet (%s)" % (name, os.path.basename(path)))
            continue
        z = np.load(path)
        E, O = np.asarray(z["E"], float), np.asarray(z["O"], float)
        em, om = E.mean(axis=1), O.mean(axis=1)
        np.savez(os.path.join(HERE, "fields_centred", name + ".npz"), E=E - em[:, None], O=O - om[:, None], removed_E=em, removed_O=om)
        b = lambda a: a.reshape(8, 6).mean(axis=1)
        rep[name] = {"source": path, "E_overall_mean": float(E.mean()), "O_overall_mean": float(O.mean()), "E_phi_mean_per_eta_bin": b(em).tolist(),
                     "O_phi_mean_per_eta_bin": b(om).tolist(), "rms_E_centred": float(np.sqrt(np.mean((E - em[:, None]) ** 2))),
                     "rms_O_centred": float(np.sqrt(np.mean((O - om[:, None]) ** 2)))}
        print("%-15s removed: E overall %+.2e (per eta bin x1e4: %s) ; O per eta bin x1e4: %s ; rms left: E %.2e, O %.2e"
              % (name, E.mean(), " ".join("%+.2f" % (1e4 * v) for v in b(em)), " ".join("%+.2f" % (1e4 * v) for v in b(om)),
                 rep[name]["rms_E_centred"], rep[name]["rms_O_centred"]))
    json.dump(rep, open(os.path.join(HERE, "nj_centre_fields.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

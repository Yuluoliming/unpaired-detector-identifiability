import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path("scripts_bench").resolve()))
import bench_common as bc
for sample in ("jpsi","upsilon1s","z"):
    splits = bc.load_splits(sample); test = splits["test"]
    truth_mass = bc.mass_of(test["truth"]); reco_mass = bc.mass_of(test["reco"])
    identity = bc.w1_1d(reco_mass, truth_mass)
    floor = bc.finite_sample_floor(truth_mass)
    floor_reco = bc.finite_sample_floor(reco_mass)
    print(sample, "n_test", len(test["truth"]),
          "identity W1 %.4f GeV" % identity, "truth floor %.4f" % floor, "reco floor %.4f" % floor_reco,
          "robust truth %.4f reco %.4f" % (bc.robust_half_width(truth_mass), bc.robust_half_width(reco_mass)),
          "mass mean truth %.4f reco %.4f" % (truth_mass.mean(), reco_mass.mean()))

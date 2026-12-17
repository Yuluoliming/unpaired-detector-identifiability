"""Fix the double division by 5 in every script that calls net.sample directly.

NeuralResponse.condition() divides the first input by 5 internally, so callers must pass
the natural log of pT. The gauge scripts passed log(pt)/5, which the model then divided
again -- the network saw log(pt)/25, an input it was never trained on. Together with the
q = 0 bug this is why the analysis numbers disagreed with the simulator's own output.

The correct convention, as used by fit_anchors_v2.sample_bins_v2 and by
FastSimulator.reco_from_truth, is: sample(log(pt), eta, q).
"""
import pathlib
import re

ROOT = pathlib.Path(".")
files = sorted(ROOT.glob("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/*.py"))
fixed = []
for f in files:
    s = f.read_text(encoding="utf-8")
    if "net.sample(" not in s and ".model.sample(" not in s:
        continue
    orig = s
    # pattern: torch.as_tensor(np.log(...) / 5, dtype=torch.float32)
    s2 = re.sub(r"np\.log\(([^)]*)\)\s*/\s*5", r"np.log(\1)", s)
    if s2 != orig:
        f.write_text(s2, encoding="utf-8", newline="\n")
        fixed.append(f.name)
print("fixed:", fixed if fixed else "none")

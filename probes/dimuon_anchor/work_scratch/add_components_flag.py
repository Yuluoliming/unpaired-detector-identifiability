"""Make the mixture size a training option, then test K = 1.

The peak-shape diagnosis says the non-Gaussianity comes from a mixture whose component
scales spread across kinematics: the marginal residual has kurtosis 2.8 and skew +0.85 at
|eta| ~ 2 even though it is nearly Gaussian at low |eta|. A single-component Gaussian
cannot produce that spread, so K = 1 is the decisive test.

n_components was hard-coded to 3 in two places; this exposes it as --components.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")

s = s.replace('    ap.add_argument("--tag", default="v2")',
              '    ap.add_argument("--components", type=int, default=3,\n'
              '                    help="mixture components; 1 makes the response a single "\n'
              '                         "Gaussian per muon, which cannot spread its scale "\n'
              '                         "across kinematics")\n'
              '    ap.add_argument("--tag", default="v2")', 1)

s = s.replace(
    '    model = NeuralResponse(n_components=3, sig_hi=(args.sig_hi_a, 0.35, 0.35)).to(device)',
    '    n_comp = int(args.components)\n'
    '    sig_hi = (args.sig_hi_a,) + (0.35,) * (n_comp - 1)\n'
    '    model = NeuralResponse(n_components=n_comp, sig_hi=sig_hi).to(device)', 1)

s = s.replace('                "arch": {"n_components": 3, "hidden": model.hidden,',
              '                "arch": {"n_components": n_comp, "hidden": model.hidden,', 1)

p.write_text(s, encoding="utf-8", newline="\n")
print("--components added")

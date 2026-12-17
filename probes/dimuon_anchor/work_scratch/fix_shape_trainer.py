"""Give the shape-loss trainer the same two knobs as the moment-loss trainer.

fit_anchors.py carries the distributional shape objective (smoothed cumulative fractions
inside a ladder of mass windows) -- the closest analogue in this codebase to the OTUS
sliced-Wasserstein term. But it hardcodes sig_hi = (sig_hi_a, 0.35, 0.35), so the angular
cap cannot be tightened there, and its --components is ignored for the same reason as in
the other trainer.

Both are fixed so the shape objective can be tested on the corrected architecture rather
than on the one where it previously failed at a sigma ratio of 56.7.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors.py")
s = p.read_text(encoding="utf-8")

s = s.replace(
    '    ap.add_argument("--sig-hi-a", type=float, default=0.35,',
    '    ap.add_argument("--sig-hi-bc", type=float, default=0.35,\n'
    '                    help="cap on sigma(deta) and sigma(dphi); the physical "\n'
    '                         "resolution is ~1e-4")\n'
    '    ap.add_argument("--sig-hi-a", type=float, default=0.35,', 1)

s = s.replace(
    '    model = NeuralResponse(n_components=args.components, sig_hi=(args.sig_hi_a, 0.35, 0.35)).to(device)',
    '    n_comp = max(1, int(args.components))\n'
    '    ladder = tuple(1.0 + 0.5 * i for i in range(n_comp))\n'
    '    sig_hi = (args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc)\n'
    '    model = NeuralResponse(n_components=n_comp, sig_hi=sig_hi,\n'
    '                           scale_ladder=ladder).to(device)', 1)

s = s.replace(
    'torch.save({"state_dict": model.state_dict(), "arch": {"n_components": args.components, "hidden": model.hidden, "n_layers": 3, "sig_hi": [args.sig_hi_a, 0.35, 0.35]}}, OUT / f"neural_response_{args.tag}.pt")',
    'torch.save({"state_dict": model.state_dict(), "arch": {"n_components": model.k, '
    '"hidden": model.hidden, "n_layers": 3, "sig_hi": [float(x) for x in sig_hi]}}, '
    'OUT / f"neural_response_{args.tag}.pt")', 1)

p.write_text(s, encoding="utf-8", newline="\n")
print("fit_anchors.py: --sig-hi-bc added, --components now builds the ladder")

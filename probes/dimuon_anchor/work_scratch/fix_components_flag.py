"""--components was a no-op: the mixture size is set by DEFAULT_LADDER.

NeuralResponse.__init__ computes self.k from len(scale_ladder) and explicitly ignores
n_components ("accepted only for backward compatibility"). So `--components 1` and
`--components 3` both produced the same K = 2 model, and the arch block written into the
fit report recorded the CLI value rather than the model's own k.

Two consequences to fix:
  * the flag must actually change the ladder, or it must be removed;
  * the report must record model.k, never the requested value.

This makes --components build a ladder of that size (scale 1, 1.5, 2, ...), and makes the
report honest.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")

old = '''    n_comp = int(args.components)
    sig_hi = (args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc)
    model = NeuralResponse(n_components=n_comp, sig_hi=sig_hi).to(device)'''
new = '''    # the component count is defined by the scale ladder, not by n_components; build a
    # ladder of the requested size so the flag actually does something
    n_comp = max(1, int(args.components))
    ladder = tuple(1.0 + 0.5 * i for i in range(n_comp))
    sig_hi = (args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc)
    model = NeuralResponse(n_components=n_comp, sig_hi=sig_hi,
                           scale_ladder=ladder).to(device)
    if model.k != n_comp:
        raise RuntimeError(f"requested {n_comp} components but built {model.k}")'''
assert old in s, "model construction not found"
s = s.replace(old, new, 1)

# the report must record the model's k, not the request
s = s.replace('                "arch": {"n_components": n_comp, "hidden": model.hidden,',
              '                "arch": {"n_components": model.k, "hidden": model.hidden,',
              1)
s = s.replace('                          "sig_hi": [float(x) for x in sig_hi]},',
              '                          "sig_hi": [float(x) for x in sig_hi],\n'
              '                          "scale_ladder": list(ladder)},', 1)

p.write_text(s, encoding="utf-8", newline="\n")
print("--components now builds the ladder; the report records model.k")

"""Fix the moment targets and initialise from the delivered checkpoint.

Two defects found by the smoke test:

1. ``cell_moments`` clipped the background-subtracted counts at zero. The clipping
   creates a spike of zeros far from the peak and inflates the excess kurtosis to
   +9.9 where the unclipped estimate is near zero. Negative weights are legitimate
   in a background-subtracted moment, so the clip is removed and the moments are
   restricted to the core window instead.

2. A randomly initialised network produces residuals large enough to make the
   simulated mass width 1.4 GeV against an 81 MeV target, so the first hundred
   steps are spent recovering a sane scale. The run now starts from the delivered
   checkpoint, which is also the honest question: does ADDING the shape terms to a
   working width fit improve the shape without breaking the width?
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_shape_loss.py")
s = p.read_text(encoding="utf-8")

old = '''    bg = np.maximum(np.polyval(np.polyfit(centres[outer], c[outer], 2), centres), 0.0)
    sig = np.maximum(c - bg, 0.0)
    if sig.sum() < 200:
        return None
    m = float(np.sum(centres * sig) / sig.sum())'''
new = '''    bg = np.polyval(np.polyfit(centres[outer], c[outer], 2), centres)
    # NO clipping: a background-subtracted histogram legitimately has negative
    # bins, and clipping them creates a spike of zeros that ruins the higher
    # moments (measured: excess kurtosis +9.9 clipped against 0.0 unclipped)
    sig = c - bg
    if not np.isfinite(sig).all() or abs(sig.sum()) < 200:
        return None
    m = float(np.sum(centres * sig) / sig.sum())'''
assert old in s, "cell_moments block not found"
s = s.replace(old, new, 1)

old2 = '''    core = np.abs(centres - m) < n_sig * sd
    w = sig * core
    if w.sum() < 100:
        return None'''
new2 = '''    core = np.abs(centres - m) < n_sig * sd
    w = sig * core
    if abs(w.sum()) < 100:
        return None'''
assert old2 in s
s = s.replace(old2, new2, 1)

# initialise from the delivered checkpoint
old3 = '''    model = NeuralResponse(n_components=3, sig_hi=(args.sig_hi_a, 0.35, 0.35)).to(device)
    with torch.no_grad():
        model.f_tail_max.fill_(args.ftail)'''
new3 = '''    model = NeuralResponse(n_components=3, sig_hi=(args.sig_hi_a, 0.35, 0.35)).to(device)
    with torch.no_grad():
        model.f_tail_max.fill_(args.ftail)
    init = OUT / "neural_response_v10_fixedboost.pt"
    if args.init_from and init.exists():
        ck = torch.load(init, map_location=device)
        model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        print(f"  initialised from {init.name}")'''
assert old3 in s
s = s.replace(old3, new3, 1)
s = s.replace('    ap.add_argument("--truth-source", default="data")',
              '    ap.add_argument("--truth-source", default="data")\n'
              '    ap.add_argument("--init-from", action="store_true", default=True)\n'
              '    ap.add_argument("--no-init-from", dest="init_from", action="store_false")')
s = s.replace('ap.add_argument("--lr", type=float, default=1e-3)',
              'ap.add_argument("--lr", type=float, default=3e-4)')
p.write_text(s, encoding="utf-8", newline="\n")
print("moments unclipped; training starts from the delivered checkpoint")

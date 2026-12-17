from pathlib import Path
p = Path("scripts_joint/structured_eta_calibration.py")
t = p.read_text(encoding="utf-8")
old = """    parser.add_argument("--device", default="cpu")"""
new = """    parser.add_argument("--device", default="cpu")
    parser.add_argument("--z-source", choices=("filtered", "prior"), default="filtered")
    parser.add_argument("--upsilon-prior", type=Path, default=ladder.UPSILON_PRIOR_DEFAULT)"""
assert old in t
t = t.replace(old, new, 1)
t = t.replace(
    '            model, ensembles, Path(args.upsilon_prior) if hasattr(args, "upsilon_prior") else ladder.UPSILON_PRIOR_DEFAULT,\n',
    '            model, ensembles, args.upsilon_prior,\n')
t = t.replace(
    '                    model, ensembles, ladder.UPSILON_PRIOR_DEFAULT, device, float(a), float(b),',
    '                    model, ensembles, args.upsilon_prior, device, float(a), float(b),')
p.write_text(t, encoding="utf-8")
print("args patched")

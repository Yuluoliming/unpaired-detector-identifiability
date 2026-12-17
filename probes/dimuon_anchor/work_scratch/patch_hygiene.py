import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")
guard = '''
# --------------------------------------------------------------------------
# DATA HYGIENE GATE
# The extrapolation study trains on J/psi + Z and must never see Upsilon data.
# Any claim about a held-out region is only meaningful if that region's anchors
# never entered the loss AND its kinematics were never loaded. This guard makes
# a leak a hard error instead of a silent one.
# --------------------------------------------------------------------------
HELD_OUT = ("ups1s",)


def enforce_hygiene(regions: list[str], allow_heldout: bool) -> None:
    leaked = [r for r in regions if r in HELD_OUT]
    if leaked and not allow_heldout:
        raise SystemExit(
            f"DATA HYGIENE VIOLATION: {leaked} are held out for the extrapolation "
            f"study and must not participate in training.\\n"
            f"Train on J/psi + Z (and optionally psi(2S), which is an "
            f"interpolation target), then evaluate on {HELD_OUT}.\\n"
            f"If you really want an ablation that trains on a held-out region, "
            f"pass --allow-heldout and its results can never be quoted as an "
            f"extrapolation.")

'''
s = s.replace("def wrap(a):", guard + "\ndef wrap(a):")
s = s.replace('    ap.add_argument("--tag", default="v2")',
              '    ap.add_argument("--tag", default="v2")\n'
              '    ap.add_argument("--allow-heldout", action="store_true",\n'
              '                    help="permit training on HELD_OUT (ablation only; "\n'
              '                         "such a model must never be quoted as an extrapolation)")')
s = s.replace("    regions = [r.strip() for r in args.regions.split(\",\") if r.strip()]",
              "    regions = [r.strip() for r in args.regions.split(\",\") if r.strip()]\n"
              "    enforce_hygiene(regions, args.allow_heldout)")
p.write_text(s, encoding="utf-8", newline="\n")
print("guard installed:", "DATA HYGIENE VIOLATION" in s)

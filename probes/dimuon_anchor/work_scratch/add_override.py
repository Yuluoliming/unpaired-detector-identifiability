import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")
log=[]
def rep(old,new,tag):
    global s
    if old not in s: log.append(("MISS",tag)); return
    s = s.replace(old,new,1); log.append(("OK",tag))

rep('''    ap.add_argument("--allow-heldout", action="store_true",''',
'''    ap.add_argument("--truth-override", default="",
                    help="per-region truth source, e.g. 'z=prior'. Needed because "
                         "the boost-to-PDG truth construction ERASES the QED "
                         "final-state-radiation shift, which is physics for the Z "
                         "and would otherwise be absorbed as a momentum-scale bias.")
    ap.add_argument("--allow-heldout", action="store_true",''',
    "cli flag")

rep('''        _MAKE = {"data": TruthMixture, "prior": PriorTruth,
                 "prior_rw": PriorReweightedTruth}
        make = _MAKE[args.truth_source]''',
'''        _MAKE = {"data": TruthMixture, "prior": PriorTruth,
                 "prior_rw": PriorReweightedTruth}
        _ovr = dict(kv.split("=", 1) for kv in args.truth_override.split(",") if "=" in kv)
        src = _ovr.get(r, args.truth_source)
        make = _MAKE[src]''',
    "per-region source")

rep('''        print(f"  {r}: {args.n_pairs:,} truth pairs from {args.truth_source}, "''',
    '''        print(f"  {r}: {args.n_pairs:,} truth pairs from {src}, "''',
    "print")
p.write_text(s, encoding="utf-8", newline="\n")
for st,tag in log: print(f"  {st:5s} {tag}")

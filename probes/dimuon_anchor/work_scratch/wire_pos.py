import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")
log=[]
def rep(old,new,tag):
    global s
    if old not in s: log.append(("MISS",tag)); return
    s = s.replace(old,new,1); log.append(("OK",tag))

# 1) import + build pmap + loud failure
rep("""    targets = load_shape_targets()
    tmap = {}""",
"""    targets = load_shape_targets()
    _pos = load_position_targets()
    pmap = {}
    for (region, ie, ip), v in _pos.items():
        # a slice must not be in both maps: the shape target already carries mu
        if region in regions and (region, ie, ip) not in targets:
            pmap.setdefault(region, {})[ie * N_PT + ip] = v
    tmap = {}""", "build pmap")

rep("""    n_bins = sum(len(v) for v in tmap.values())
    print(f"device={device}  regions={regions}  anchor bins={n_bins}")""",
"""    n_shape = sum(len(v) for v in tmap.values())
    n_pos = sum(len(v) for v in pmap.values())
    print(f"device={device}  regions={regions}  shape bins={n_shape}  "
          f"position-only bins={n_pos}")
    # Loud failure: a requested region that contributes NOTHING used to be
    # skipped silently, and the pipeline kept advertising a training set it was
    # not using (the Z case: 0 shape bins, no warning, paper claimed J/psi+Z).
    dead = [r for r in regions if not tmap.get(r) and not pmap.get(r)]
    if dead:
        raise SystemExit(
            f"REQUESTED BUT UNUSABLE: {dead} produced zero training bins. "
            f"Refusing to train on a different set than the one asked for.")""", "loud failure")

# 2) rewrite loss_fn to use both maps with a single sampling per region
old_loss = s[s.index("    def loss_fn():"):s.index("    best = (1e9, None)")]
new_loss = '''    def loss_fn():
        total = torch.zeros((), device=device); used = 0; det = {}
        for region, tm in truths.items():
            want = tmap.get(region) or {}
            pwant = pmap.get(region) or {}
            if not want and not pwant:
                continue
            m, flat = sample_bins_v2(model, tm)      # sample once per region
            for b, tgt in want.items():
                sel = flat == b
                n = int(sel.sum())
                if n < 1500:
                    continue
                s_, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                rr = torch.log(s_ / sm)
                dm = (mu - tgt["mu"]) / sm
                total = total + rr * rr + W_MU * dm * dm
                used += 1
                det[region, b] = (float(s_.detach()), sm, n, float(mu.detach()),
                                  tgt["mu"])
            # position-only slices: the resonance constrains the momentum scale,
            # not the resolution (see shape_objective.POSITION_ONLY_REGIONS)
            for b, tgt in pwant.items():
                sel = flat == b
                n = int(sel.sum())
                if n < 1500:
                    continue
                s_, mu = soft_core_sigma(m[sel], tm.mass)
                sm = tgt["sigma"]
                dm = (mu - tgt["mu"]) / sm
                total = total + W_MU * dm * dm
                used += 1
                det[region, b] = (float(s_.detach()), sm, n, float(mu.detach()),
                                  tgt["mu"])
        return total, used, det

'''
s = s.replace(old_loss, new_loss)
log.append(("OK","loss_fn rewritten"))

# 3) import the new loader
rep("from ml.shape_objective import (N_PT, load_shape_targets,",
    "from ml.shape_objective import (N_PT, load_position_targets, load_shape_targets,",
    "import")

p.write_text(s, encoding="utf-8", newline="\n")
for st,tag in log: print(f"  {st:5s} {tag}")

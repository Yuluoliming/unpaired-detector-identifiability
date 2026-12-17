import io, os
src = r"probes/2026-11-28_jpsi_weights/jpsi_weights_v5.py"
dst = r"probes/2026-11-29_bg_weight_loop/v5_with_layer_b.py"
os.makedirs(os.path.dirname(dst), exist_ok=True)
s = io.open(src, encoding="utf-8").read()

s = s.replace('"""Probe (sandbox seeds; numbers not to be quoted): the J/psi weight, fifth version.',
              '"""Probe (sandbox seeds; numbers not to be quoted): the J/psi weight, fifth version,\n'
              'with the background of the window taken from the background layer (b_for_weights.json) instead of\n'
              'the probe-level same-sign template.  This is one turn of the loop B -> data signal -> spectrum ->\n'
              'weight -> f -> B.  Copied from jpsi_weights_v5.py on 2026-11-29 03:55 PST; only the B source, the\n'
              'same-sign variant k_cell, and the output names differ.', 1)

s = s.replace('sys.path.insert(0, HERE)\nimport sideband_target_mass_rule as R',
              'sys.path.insert(0, HERE)\nsys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-11-28_jpsi_weights"))\n'
              'import sideband_target_mass_rule as R', 1)

old = '''    with open(os.path.join(os.path.dirname(HERE), "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["J"]
    OS, SS = A.load_regions_with_mass("dimuon_pairs_v1"), A.load_regions_with_mass("dimuon_pairs_ss_v1")
    ab = W1.above(OS)
    B, k_cell = {}, np.zeros(20)
    for c in J_CELLS:
        B[c] = sst[str(c)]["share_k_linear"] * float((ab & (OS["cell"] == c) & (OS["region"] == 0)).sum())
        k_cell[c] = sst[str(c)]["share_k_linear"] / sst[str(c)]["SS_over_OS"]'''
new = '''    with open(os.path.join(os.path.dirname(HERE), "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["J"]
    with open(os.path.join(os.path.dirname(HERE), "2026-11-29_background_layer", "b_for_weights.json"), encoding="utf-8") as f:
        bfw = json.load(f)["cells"]["J"]
    OS, SS = A.load_regions_with_mass("dimuon_pairs_v1"), A.load_regions_with_mass("dimuon_pairs_ss_v1")
    ab = W1.above(OS)
    B, k_cell, B_probe, sB = {}, np.zeros(20), {}, {}
    for c in J_CELLS:
        B[c] = float(bfw[str(c)]["B"])
        sB[c] = float(bfw[str(c)]["sB"])
        n_ss_c = float(((SS["region"] == 0) & (SS["cell"] == c)).sum())
        k_cell[c] = B[c] / max(n_ss_c, 1.0)
        B_probe[c] = sst[str(c)]["share_k_linear"] * float((ab & (OS["cell"] == c) & (OS["region"] == 0)).sum())
    print("B from b_for_weights.json; the probe template B for comparison:")
    for c in J_CELLS:
        print(" %3d | layer %9.1f +- %6.1f | probe %9.1f | difference %+.2f%% of probe" % (c, B[c], sB[c], B_probe[c], 100.0 * (B[c] / B_probe[c] - 1.0)))'''
assert old in s
s = s.replace(old, new, 1)

s = s.replace('res = {"line": SB.LINE, "B_per_cell": {str(c): B[c] for c in J_CELLS}}',
              'res = {"line": SB.LINE, "B_source": "probes/2026-11-29_background_layer/b_for_weights.json (the layer)", '
              '"B_per_cell": {str(c): B[c] for c in J_CELLS}, "sB_per_cell": {str(c): sB[c] for c in J_CELLS}, '
              '"B_probe_template_per_cell": {str(c): B_probe[c] for c in J_CELLS}}', 1)

s = s.replace('jpsi_weight_recipe_v5.npz', 'jpsi_weight_recipe_v5_layerb.npz')
s = s.replace('jpsi_weights_v5.json', 'jpsi_weights_v5_layerb.json')
io.open(dst, "w", encoding="utf-8", newline="\n").write(s)
print("written", dst, len(s))

import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    ap.add_argument("--tag", default="v2")',
'''    ap.add_argument("--ftail", type=float, default=0.12,
                    help="cap on the total tail weight. The J/psi anchor width "
                         "prefers ~0 (see results/ml/tail_sensitivity.json): the "
                         "default 0.12 widens sigma_m by 9.5%%, which is the whole "
                         "10%% closure tolerance.")
    ap.add_argument("--tag", default="v2")''')
s = s.replace("    model = NeuralResponse(n_components=3, sig_hi=(args.sig_hi_a, 0.35, 0.35)).to(device)",
'''    model = NeuralResponse(n_components=3, sig_hi=(args.sig_hi_a, 0.35, 0.35)).to(device)
    with torch.no_grad():
        model.f_tail_max.fill_(args.ftail)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched --ftail")

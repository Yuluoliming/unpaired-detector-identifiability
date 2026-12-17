import re
p='C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/truth_map_properties.py'
s=open(p,encoding='utf-8').read()
s=s.replace('from ml.validate_hist import load_kinematics  # noqa: E402',
            'from ml.validate_hist import load_kinematics  # noqa: E402\nfrom ml.spectra_closure import load_window  # noqa: E402')
s=s.replace('''    # (d) common scale of the two three-momenta''','''    # (c2) the archived projection measurement, on the observed sample it used
    obs = load_window(M0 - 0.15, M0 + 0.15, cap=N)
    no = min(obs["m"].size, N)
    o1, o2 = rebuild_at_mass_4vec(obs["pt1"][:no], obs["eta1"][:no], obs["phi1"][:no],
                                  obs["pt2"][:no], obs["eta2"][:no], obs["phi2"][:no], M0)
    ok1, ok2 = kin_from_muons(o1), kin_from_muons(o2)
    oc1 = wrap_phi(ok1["phi"] - obs["phi1"][:no])
    oc2 = wrap_phi(ok2["phi"] - obs["phi2"][:no])
    ob1 = ok1["eta"] - obs["eta1"][:no]
    ob2 = ok2["eta"] - obs["eta2"][:no]
    c2 = {
        "n_events": int(no),
        "muon_phi": stats(np.concatenate([oc1, oc2])),
        "muon_eta": stats(np.concatenate([ob1, ob2])),
        "pair_relative_dphi": stats(wrap_phi(oc1 - oc2)),
        "pair_relative_deta": stats(ob1 - ob2),
    }

    # (d) common scale of the two three-momenta''')
s=s.replace('''        "c_rebuilt_minus_observed": {
            "muon_phi": stats(dphi_c), "muon_eta": stats(deta_c),
        },''','''        "c_rebuilt_minus_observed": {
            "muon_phi": stats(dphi_c), "muon_eta": stats(deta_c),
        },
        "c2_archived_projection_check": c2,''')
open(p,'w',encoding='utf-8').write(s)
print('patched')

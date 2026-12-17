p='C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/truth_map_properties.py'
s=open(p,encoding='utf-8').read()
s=s.replace('''        "muon_phi": stats(np.concatenate([oc1, oc2])),
        "muon_eta": stats(np.concatenate([ob1, ob2])),''','''        "muon_phi": stats(np.concatenate([oc1, oc2])),
        "muon_eta": stats(np.concatenate([ob1, ob2])),
        "muon1_phi": stats(oc1), "muon1_eta": stats(ob1),
        "muon2_phi": stats(oc2), "muon2_eta": stats(ob2),''')
open(p,'w',encoding='utf-8').write(s)
print('ok')
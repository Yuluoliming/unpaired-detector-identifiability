
import json, shutil, yaml
from pathlib import Path
ROOT=Path('.')
MAP=ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
bak=MAP.with_suffix('.yaml.bak_fixes2')
if not bak.exists(): shutil.copy2(MAP,bak)
m=yaml.safe_load(MAP.read_text(encoding='utf-8'))
q=m['quantities']
trans=['mcnemar_p','power_delta','power_slices','nuisance_pass_spread','peak_shift_vertex_mev','per_cell_fwhm_over_sigma','mass_window_low','mass_window_high','truth_band_confidence_pct','truth_band_low_pct','truth_band_high_pct','pythia_version']
for i in trans:
    d=q[i]
    d.pop('note',None)
    d['description']=d.get('description','').replace(' (text source)','')
    d['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/transcribed.json','path':['quantities',i,'value']}
    d['transcribed']=True
# recomputed / repointed
q['n_11368_raw']['description']='data entries in the fourth high-pT cell (abseta 1.8-2.4, apt 40-200 GeV)'
q['n_11368_raw'].pop('note',None)
q['n_11368_raw']['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/n_11368_raw.json','path':['value']}
q['counts_2358_raw']['description']='counts between 3.0 and 3.2 GeV in the fourth high-pT cell'
q['counts_2358_raw'].pop('note',None)
q['counts_2358_raw']['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/counts_2358_raw.json','path':['value']}
q['fwhm_data_raw_69p9']['description']='raw data J/psi FWHM, MeV'
q['fwhm_data_raw_69p9'].pop('note',None)
q['fwhm_data_raw_69p9']['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w0_background_fraction.json','path':['estimator_B','raw_fwhm_MeV']}
q['z_gen_peak_gev']['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_isolation.json','path':['isolation_experiment','stages','after_Pythia_QED_on','median_GeV']}
q['z_data_peak_gev']['source']={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json','path':['regions','z','inclusive','fit','mu']}
# derived expressions no longer strip thousands separators
q['n_11368']['expr']='float(q["n_11368_raw"])'
q['counts_2358']['expr']='float(q["counts_2358_raw"])'
MAP.write_text(yaml.safe_dump(m,sort_keys=False,allow_unicode=False,width=120),encoding='utf-8',newline='\n')
print('updated',len(trans),'transcribed + 5 recomputed; size',MAP.stat().st_size)

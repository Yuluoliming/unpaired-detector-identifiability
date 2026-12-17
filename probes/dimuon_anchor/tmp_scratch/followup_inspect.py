from pathlib import Path
import yaml, hashlib, re, collections
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'); s=p.read_text(encoding='utf-8')
print('sha256',hashlib.sha256(p.read_bytes()).hexdigest())
print('bytes',p.stat().st_size)
for pat in ['\\section{','\\end{document}','\\begin{figure','\\begin{table}','\\begin{equation']:
    print(pat, s.count(pat.replace('\\\\','\\')))
m=yaml.safe_load(Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml').read_text(encoding='utf-8'))
qs=m['quantities']; os=m['occurrences']
print('quantities',len(qs),'occurrences',len(os))
cc=collections.Counter(v.get('category') for v in qs.values())
print('categories',dict(cc))
# occurrence qid coverage
occ_q=collections.Counter(o.get('quantity') for o in os)
print('occ qids',len(occ_q),'missing in qs',[k for k in occ_q if k not in qs][:20])
for key in ['roundtrip_bound','pair_pt_median','anchor_err_min_pct','family_advantage_ratio','withdrawn_family_advantage','z_excess_vs_807_pct','cm_bins_high','dataset_size_gb','n_recorded_values','train12_slope','train_hist_slope','closure_soft_pass','closure_hist_pass','flat_best4_over_floor','flat_median4_over_floor','err_meas_min_pct','err_meas_max_pct','four_cells','bootstrap_p16','bootstrap_p84','z_reweight_bound','numeric_agreement_tolerance','agreement_tolerance','z_position_near','z_position_far']:
    if key in qs:
        print('---',key); print(yaml.safe_dump({key:qs[key]},allow_unicode=True,sort_keys=False).strip())
    else:
        print('---',key,'ABSENT')

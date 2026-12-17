import yaml, json, re, shutil
from pathlib import Path

p = Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
shutil.copyfile(p, 'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml.bak_m3')
d = yaml.safe_load(p.read_text(encoding='utf-8'))
q = d['quantities']; occ = d['occurrences']

def collapse(s): return re.sub(r"\s+"," ",s).strip()
paper = collapse(Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8'))

# --- quantity edits ---
q['roundtrip_bound'] = {'category':'result','description':'maximum relative error of the rebuild round trip','expr':'q["roundtrip_max_rel_err"]'}
q['pair_pt_median']['description'] = 'round-trip test-case pair pT, GeV'
q['muon_pt_truth']['description'] = 'truth muon pT in the round-trip test case, GeV'
q['muon_pt_rebuilt_high']['description'] = 'higher reconstructed muon pT in the round-trip test case, GeV'
q['mean_sq_log_neural'] = {'category':'result','description':'mean squared log width ratio of the network arm over the 20 common held-out cells','source':{'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q8_primary_endpoint.json','path':['mean_sq_log_neural']}}
q['mean_sq_log_family'] = {'category':'result','description':'mean squared log width ratio of the family arm over the 20 common held-out cells','source':{'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q8_primary_endpoint.json','path':['mean_sq_log_family']}}
q['family_advantage_ratio'] = {'category':'derived','description':'network-to-family ratio of the mean squared log width residual, same estimator','expr':'q["mean_sq_log_neural"]/q["mean_sq_log_family"]'}
q['n_cells_gt2pct'] = {'category':'result','description':'number of usable anchor cells with measured error above 2 percent','expr':'len([c for c in q["cells"] if c.get("usable") and c["err_meas_pct"]>2.0])'}
q['err_meas_gt2_min'] = {'category':'result','description':'smallest measured anchor error among the cells above 2 percent, percent','expr':'min([c["err_meas_pct"] for c in q["cells"] if c.get("usable") and c["err_meas_pct"]>2.0])'}
q['err_meas_gt2_max'] = {'category':'result','description':'largest measured anchor error among the cells above 2 percent, percent','expr':'max([c["err_meas_pct"] for c in q["cells"] if c.get("usable") and c["err_meas_pct"]>2.0])'}
q['n_cells_3p5_5'] = {'category':'structural','description':'three of the four cells above 2 percent lie in the 3.5--5 GeV range','reason':'cell-range count; definition, not measurement'}
q['range_3p5'] = {'category':'structural','description':'lower edge of the 3.5--5 GeV cell range','reason':'bin boundary; definition, not measurement'}
q['range_5'] = {'category':'structural','description':'upper edge of the 3.5--5 GeV cell range','reason':'bin boundary; definition, not measurement'}
q['n_cells_40_200'] = {'category':'structural','description':'one of the four cells above 2 percent lies in the 40--200 GeV range','reason':'cell-range count; definition, not measurement'}
q['range_40'] = {'category':'structural','description':'lower edge of the 40--200 GeV cell range','reason':'bin boundary; definition, not measurement'}
q['range_200'] = {'category':'structural','description':'upper edge of the 40--200 GeV cell range','reason':'bin boundary; definition, not measurement'}
q['n_unevaluated_slice'] = {'category':'structural','description':'one of the 36 slices is not evaluated in the high-rho closure run','reason':'count stated in the paper; run bookkeeping'}
q['cm_total_slices'] = {'category':'structural','description':'total number of slices in the closure denominator','reason':'count stated in the paper; run bookkeeping'}
q['dataset_shards'] = {'category':'dataset','description':'per-shard compressed sizes of the pair-level dataset','source':{'kind':'json','file':'D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/manifest.json','path':['shards']}}
q['dataset_size_gb'] = {'category':'derived','description':'compressed size of the pair-level dataset, GB (decimal)','expr':'sum(s["size_mb"] for s in q["dataset_shards"])/1000.0'}
q['n_recorded_values'] = {'category':'result','description':'number of registered recorded values in the number map; R3 must reproduce the count','source':{'kind':'unsourced'},'reason':'R3 will rerun the closure; the 554 count is not yet reproduced from a real artifact. The previous STATUS.md reference is forbidden as a source.'}

retired = {
 'withdrawn_family_advantage':'number deleted from the paper in M3 (14.4x family advantage was withdrawn)',
 'separate_toy_rise_pct':'number deleted from the paper in M3 (separate, non-comparable toy)',
 'z_withdrawn_ratio_low':'number deleted from the paper in M3 (withdrawn cross-estimator ratio)',
 'z_withdrawn_ratio_high':'number deleted from the paper in M3 (withdrawn cross-estimator ratio)',
 'b_curvature_1p5_claim':'number deleted from the paper in M3 (rejected 1.5 percent claim)',
 'forward_err_low_pct':'replaced in M3 by the four cells above 2 percent',
 'forward_err_high_pct':'replaced in M3 by the four cells above 2 percent',
}
for k, reason in retired.items():
    q[k]['retired'] = True
    q[k]['reason'] = q[k].get('reason','') + ' | ' + reason

# --- remove stale occurrences ---
kept=[]; removed=[]
for o in occ:
    a=collapse(o.get('anchor',''))
    if a and paper.count(a)!=1:
        removed.append(o)
    else:
        kept.append(o)
print('removed stale',len(removed))
print('retired occ still present',[(o['quantity'],o.get('text')) for o in kept if o['quantity'] in retired])

# remove any retired-quantity occurrences regardless
kept=[o for o in kept if o['quantity'] not in retired]

# --- add new occurrences ---
new=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/m3_anchors.json',encoding='utf-8'))
for e in new:
    o={'quantity':e['quantity'],'anchor':e['anchor'],'text':e['text'],'nth':1,'round':e['round'],'section':e['section']}
    kept.append(o)

rounds={'roundtrip_bound':'sig2','n_cells_gt2pct':'int','n_cells_3p5_5':'int','n_cells_40_200':'int','n_unevaluated_slice':'int','cm_total_slices':'int','cm_pass_low':'int','cm_bins_low':'int','cm_pass_high':'int','cm_bins_high':'int','network_only':'int','n_cells_usable':'int','n_train_anchors':'int','dataset_n_shards':'int','pt_100':'int'}
for o in kept[-len(new):]:
    if o['quantity'] in rounds: o['round']=rounds[o['quantity']]

d['occurrences']=kept
p.write_text(yaml.safe_dump(d,allow_unicode=True,sort_keys=False,width=1000),encoding='utf-8')
print('quantities',len(q),'occurrences',len(kept))

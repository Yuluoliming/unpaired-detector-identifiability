import csv, json, re

def collapse(s):
    return re.sub(r"\s+", " ", s).strip()

paper = collapse(open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex', encoding='utf-8').read())
rows = list(csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv', encoding='utf-8')))
byid = {r['occ_id']: r for r in rows}

# occ_id -> quantity mapping for the 56 unmapped occurrences
mapping = {
 'occ_0050':'family_advantage_ratio',
 'occ_0163':'roundtrip_bound','occ_0165':'pair_pt_median','occ_0166':'muon_pt_truth','occ_0167':'muon_pt_rebuilt_high',
 'occ_0288':'median_anchor_err_pct','occ_0289':'anchor_err_min_pct','occ_0290':'anchor_err_max_pct','occ_0291':'n_cells_usable',
 'occ_0298':'cond_npz_measured','occ_0299':'n_cells_gt2pct','occ_0300':'err_meas_gt2_min','occ_0301':'err_meas_gt2_max',
 'occ_0302':'n_cells_3p5_5','occ_0303':'range_3p5','occ_0304':'range_5','occ_0305':'n_cells_40_200',
 'occ_0306':'range_40','occ_0307':'range_200',
 'occ_0399':'network_only','occ_0400':'mcnemar_p','occ_0401':'family_advantage_ratio','occ_0402':'sign_flip_p',
 'occ_0658':'injection_width_high','occ_0659':'n_train_anchors','occ_0660':'injection_width_rise_controlled',
 'occ_0746':'z_free_voigt_gauss_807','occ_0747':'z_excess_vs_807_pct',
 'occ_0770':'z_model_over_data_min','occ_0771':'z_model_over_data_max',
 'occ_0805':'z_rel_deconv_min','occ_0806':'z_rel_deconv_max','occ_0807':'z_voigt_min','occ_0808':'z_voigt_max',
 'occ_0832':'theta0_b','occ_0833':'b_pt_100_pct','occ_0834':'pt_100','occ_0835':'ups2s_pdg_mass','occ_0836':'z_pdg_mass',
 'occ_0925':'cm_pass_low','occ_0926':'cm_bins_low','occ_0927':'cm_rho_high','occ_0928':'cm_amp_high_pct',
 'occ_0929':'cm_pass_high','occ_0930':'cm_bins_high','occ_0931':'n_unevaluated_slice','occ_0932':'cm_total_slices',
 'occ_0933':'cm_bound_pct','occ_0934':'cm_shift_jpsi_mev',
 'occ_0957':'n_pairs','occ_0958':'dataset_n_shards','occ_0959':'dataset_size_gb',
 'occ_0969':'roundtrip_bound','occ_0971':'pair_pt_median','occ_0972':'muon_pt_truth','occ_0973':'muon_pt_rebuilt_high',
}

out = []
for oid, qid in mapping.items():
    r = byid[oid]
    text = r['text']; ctx = r['context']
    core = ctx
    if core.startswith('...'): core = core[3:]
    if core.endswith('...'): core = core[:-3]
    # locate context in full
    if paper.count(core) != 1:
        print('CTX_NOT_UNIQUE', oid, paper.count(core), repr(core[:60]))
        continue
    base = paper.find(core)
    p = core.find(text)
    if p < 0:
        print('TEXT_NOT_IN_CTX', oid, text); continue
    # if context contains text multiple times, choose occurrence closest to context center
    poss = [m.start() for m in re.finditer(re.escape(text), core)]
    if len(poss) > 1:
        p = min(poss, key=lambda x: abs(x - len(core)/2))
    pos = base + p
    if paper[pos:pos+len(text)] != text:
        print('MISMATCH', oid); continue
    anchor = None
    for n in (80,120,160,220,300,400,550,700):
        e = pos + n
        while e < len(paper) and paper[e] != ' ': e += 1
        cand = paper[pos:e].strip()
        if len(cand.split()) >= 6 and paper.count(cand) == 1 and cand.find(text) == 0:
            anchor = cand; break
    if anchor is None:
        # prepend words one by one until unique
        head = paper[:pos].rstrip()
        tail_end = pos + 120
        while tail_end < len(paper) and paper[tail_end] != ' ': tail_end += 1
        tail = paper[pos:tail_end].strip()
        for k in range(1, 60):
            parts = head.split(' ')
            pre = ' '.join(parts[-k:])
            cand = pre + ' ' + tail
            if paper.count(cand) == 1 and cand.find(text) == 0:
                anchor = cand; break
    if anchor is None:
        print('NO_ANCHOR', oid, text); continue
    out.append({'occ_id':oid,'quantity':qid,'text':text,'anchor':anchor,'section':r['section'],'round':'auto'})
    print(oid, qid, repr(text), len(anchor.split()), repr(anchor[:70]))
json.dump(out, open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/m3_anchors.json','w',encoding='utf-8'), ensure_ascii=False, indent=1)
print('TOTAL', len(out), 'of', len(mapping))

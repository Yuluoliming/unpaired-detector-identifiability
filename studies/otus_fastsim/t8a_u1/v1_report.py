# -*- coding: utf-8 -*-
import json, sys, hashlib, statistics

path = sys.argv[1] if len(sys.argv) > 1 else r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json'
raw = open(path, 'rb').read()
print('sha256:', hashlib.sha256(raw).hexdigest().upper())
J = json.loads(raw.decode('utf-8'))
print('status:', J.get('status'), 'report_only:', J.get('report_only'))
b = J.get('bootstrap', {})
print('bootstrap: requested=%s completed=%s missing=%s fallbacks100=%s wall_s=%s' % (b.get('n_cells_requested'), b.get('n_cells_completed'), b.get('missing'), b.get('n_100rep_fallbacks'), b.get('wall_s')))
print('timeouts:', json.dumps(b.get('timeouts'), ensure_ascii=False))
print('failures:', json.dumps(b.get('failures'), ensure_ascii=False))
print('reproduction:', json.dumps(J.get('reproduction'), ensure_ascii=False)[:600])
print()
hb = J.get('headline', {})
r3 = hb.get('requested_three_conventions', {})
for scope in ('all_states', 'jpsi_psi2s', 'jpsi_psi2s_ipt0', 'jpsi_psi2s_ipt_le1'):
    print('== scope', scope)
    for v in ('original', 'filter_only', 'both'):
        s = r3.get(v, {}).get(scope, {})
        print('  %-11s measured=%-4s ge3=%-3s exp_variant=%-8s exp_k5ref=%s' % (v, s.get('n_measured'), s.get('n_abs_pull_ge_3'), round(s.get('expected_0.27pct_x_n_measured_this_variant') or -1, 4), round(s.get('expected_0.27pct_x_k5_reference_n_tests') or -1, 4)))
print()
print('sensitivity:', json.dumps(hb.get('sensitivity'), ensure_ascii=False)[:800])
print()
print('common_measured_set:', json.dumps(J.get('common_measured_set'), ensure_ascii=False)[:800])
print()
print('original_22_survival:', json.dumps(J.get('original_22_survival'), ensure_ascii=False)[:1200])
print()
# bootstrap vs fit-error ratios from 'both' entries
ratios_mu = []; ratios_sg = []
for rec in J.get('variants', {}).get('both', {}).get('entries', []):
    if rec.get('status') != 'measured': continue
    e = rec.get('bootstrap') or {}
    if not e: continue
    for key, acc in (('mu', ratios_mu), ('sigma', ratios_sg)):
        k5 = rec.get('err_bias'); used = rec.get('err_bias_used')
        if k5 and used: acc.append(used / k5)
print('ratio boot/fit: mu n=%d median=%.3f min=%.3f max=%.3f' % (len(ratios_mu), statistics.median(ratios_mu), min(ratios_mu), max(ratios_mu)))
print('ratio boot/fit: sigma n=%d median=%.3f min=%.3f max=%.3f' % (len(ratios_sg), statistics.median(ratios_sg), min(ratios_sg), max(ratios_sg)))
print()
print('notes:', json.dumps(J.get('notes'), ensure_ascii=False)[:1500])
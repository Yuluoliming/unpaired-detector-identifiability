import json,sys,statistics
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\W1_unit_test.json',encoding='utf-8'))
print('KEYS', list(d.keys()))
rows=d.get('rows') or d.get('seeds')
print('NROWS', len(rows))
print('ROW0', json.dumps(rows[0], ensure_ascii=False))
ds=[r.get('dsigma_sigma') or r.get('d_sigma_sigma') or r.get('dsigma_over_sigma') for r in rows]
dm=[r.get('dmu_sigma') or r.get('d_mu_sigma') or r.get('dmu_over_sigma') for r in rows]
print('DS', [round(x,4) for x in ds])
print('DM', [round(x,4) for x in dm])
print('MEANABS_DM', round(statistics.mean(abs(x) for x in dm),4))
print('MEANABS_DS', round(statistics.mean(abs(x) for x in ds),4))
print('MEANDS', round(statistics.mean(ds),4))
print('MEDABS_DS', round(statistics.median(abs(x) for x in ds),4))
print('NEG', sum(1 for x in ds if x<0), 'POS', sum(1 for x in ds if x>0))
print('SUMMARY', json.dumps(d.get('summary') or d.get('aggregate'), ensure_ascii=False)[:1200])
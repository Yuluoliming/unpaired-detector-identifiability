import json, pathlib
o = json.loads(pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S9_training.json').read_text(encoding='utf-8'))
print('schema', o['schema'], 'total_s', o['timing_seconds'])
print('gpu', o['gpu'], 'device_used', o['device_used'], 'cpu_fallback', o['cpu_fallback'])
print('gpu_summary', json.dumps(o.get('gpu_summary'), ensure_ascii=False)[:400])
for n, r in sorted(o['configs'].items()):
    print(n, r['epochs_run'], 'best', r['best_epoch'], '%.6f' % r['best_val_loss'], '%.1f s' % r['train_seconds'], 'early', r['stopped_early'], 'cap', r['hit_time_cap'], 'params', r['n_params'], 'gpu_peak', r.get('gpu_peak_mib'))
print('shared', o.get('shared_training'))
print('notes', json.dumps(o.get('notes'), ensure_ascii=False)[:600])
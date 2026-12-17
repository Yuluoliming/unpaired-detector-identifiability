import json, io
for name in ('U0_setup','U4_old_compare','U4_data_hist'):
    d = json.load(io.open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\%s.json' % name, encoding='utf-8'))
    print('===', name, list(d.keys()))
    if name=='U0_setup':
        for k in ('u02_rebuild_module','u03_pair_dataset','u04_b0_placeholder','u05_12353','grid','wall_s'):
            print('--',k, json.dumps(d.get(k), ensure_ascii=False)[:700])
    if name=='U4_old_compare':
        print(json.dumps({k:d[k] for k in d if k!='rows'}, ensure_ascii=False)[:900])
    if name=='U4_data_hist':
        print(json.dumps({k:d[k] for k in d if k not in ('cells','hist')}, ensure_ascii=False)[:900])

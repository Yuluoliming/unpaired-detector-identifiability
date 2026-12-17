
import glob, os, datetime, json
files = sorted(glob.glob('D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-*.npz'))
print('n_files', len(files))
for f in files[:2]+files[-2:]:
    print(os.path.basename(f), datetime.datetime.fromtimestamp(os.path.getmtime(f)).isoformat())
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CHECK_75p4MeV_2026-11-04.md','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md']:
    print(p, datetime.datetime.fromtimestamp(os.path.getmtime(p)).isoformat())

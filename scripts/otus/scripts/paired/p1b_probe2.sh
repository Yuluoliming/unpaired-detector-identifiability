#!/bin/bash
set -u
curl -s -m 90 "https://opendata.cern.ch/api/records/7744?expand=true" -o /tmp/rec7744.json
python3 - <<'PY'
import json, math
d = json.load(open('/tmp/rec7744.json'))
meta = d['metadata']
files = meta.get('files') or []
print('metadata.files entries:', len(files))
if files:
    print('first entry keys:', sorted(files[0].keys()))
    sizes = [f.get('size', 0) for f in files]
    print('total: %.1f GiB over %d files' % (sum(sizes)/1024**3, len(files)))
    print('per file: %.2f GiB first, %.2f GiB median' % (sizes[0]/1024**3, sorted(sizes)[len(sizes)//2]/1024**3))
    print('first key:', files[0].get('key'))
    print('uri sample:', files[0].get('uri') or files[0].get('links'))
    n = meta.get('distribution', {})
    print('distribution:', json.dumps(n)[:200])
    # pilot subset estimate
    n_events = 2_900_587
    per_file = n_events / len(files)
    for need in (10_000, 50_000, 200_000):
        k = math.ceil(need / per_file)
        print('%7d events -> %3d file(s) = %6.1f GiB' % (need, k, sum(sorted(sizes)[:k])/1024**3))
else:
    print('keys with file info:', [k for k in meta if 'file' in k or 'bucket' in k or 'distrib' in k])
    print('_file_indices:', str(meta.get('_file_indices'))[:300])
    print('_bucket:', str(meta.get('_bucket'))[:200])
    print('distribution:', str(meta.get('distribution'))[:300])
PY

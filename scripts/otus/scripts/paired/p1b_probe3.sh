#!/bin/bash
set -u
curl -s -m 90 "https://opendata.cern.ch/api/records/7744?expand=true" -o /tmp/rec7744.json
python3 - <<'PY'
import json, math
d = json.load(open('/tmp/rec7744.json'))
meta = d['metadata']
entries = []
for index in meta.get('_file_indices', []):
    entries.extend(index.get('files', []))
sizes = [f.get('size', 0) for f in entries]
print('file entries:', len(entries), '| total %.1f GiB' % (sum(sizes)/1024**3))
avail = {}
for f in entries:
    avail[f.get('availability', '?')] = avail.get(f.get('availability', '?'), 0) + 1
print('availability:', avail)
for f in entries[:3]:
    print('  key:', f.get('key'), '| %.2f GiB |' % (f.get('size', 0)/1024**3), f.get('checksum', '')[:20])
n_events = meta['distribution']['number_events']
per_file = n_events / len(entries)
print('events/file ~ %.0f' % per_file)
for need in (10_000, 50_000, 200_000):
    k = math.ceil(need / per_file)
    print('%7d events -> %3d file(s) = %6.1f GiB' % (need, k, sum(sorted(sizes)[:k])/1024**3))
first = entries[0]['key'] if entries else ''
open('/tmp/first_key.txt', 'w').write(first)
PY
FIRST=$(cat /tmp/first_key.txt)
echo "=== HEAD the first file (no download) ==="
echo "url: https://opendata.cern.ch/record/7744/files/$FIRST"
curl -sIL -m 120 -o /dev/null -w "http=%{http_code} length=%{size_download} type=%{content_type}\n" \
  "https://opendata.cern.ch/record/7744/files/$FIRST"

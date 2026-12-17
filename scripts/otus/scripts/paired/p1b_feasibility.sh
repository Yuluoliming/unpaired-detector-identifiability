#!/bin/bash
# P1b feasibility: what does CERN Open Data record 7744 actually contain, and how
# small can the pilot subset be? Read-only: no data files are downloaded.
set -u
echo "=== record metadata (API) ==="
curl -s -m 60 "https://opendata.cern.ch/api/records/7744" | python3 -c '
import json, sys
d = json.load(sys.stdin)
meta = d.get("metadata", {})
files = meta.get("_files", [])
print("title      :", meta.get("title"))
print("files      :", len(files))
total = sum(f.get("size", 0) for f in files)
print("total size : %.1f GiB" % (total / 1024**3))
if files:
    print("per file   : %.2f GiB (first), %.2f GiB (median)" % (
        files[0].get("size", 0) / 1024**3,
        sorted(f.get("size", 0) for f in files)[len(files)//2] / 1024**3))
    print("first key  :", files[0].get("key"))
    print("datasets   :", sorted({f.get("dataset", "?") for f in files}))
'
echo
echo "=== is a single file reachable without downloading it? (HEAD) ==="
FIRST=$(curl -s -m 60 "https://opendata.cern.ch/api/records/7744" | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(d["metadata"]["_files"][0]["key"])
')
echo "first file: $FIRST"
curl -sIL -m 90 -o /dev/null -w "http=%{http_code} content_length=%{size_download} type=%{content_type}\n" \
  "https://opendata.cern.ch/record/7744/files/$FIRST"
echo
echo "=== how many files would a 50k-event pilot need? ==="
curl -s -m 60 "https://opendata.cern.ch/api/records/7744" | python3 -c '
import json, sys
d = json.load(sys.stdin)
files = d["metadata"]["_files"]
n_events = 2_900_587
per_file = n_events / len(files)
need = 50_000
import math
k = math.ceil(need / per_file)
sizes = sorted(f.get("size", 0) for f in files)
print("events/file ~ %.0f ; %d events needs %d files = %.1f GiB" % (
    per_file, need, k, sum(sizes[:k]) / 1024**3))
print("for 10k events: %d file(s) = %.1f GiB" % (math.ceil(10_000/per_file),
      sum(sizes[:math.ceil(10_000/per_file)]) / 1024**3))
'

import collections, sys
p = r"D:\otus_program_data\dimuon_anchor\zpriors\zwriter_v2.csv"
c = collections.Counter(); bad = 0; n = 0
with open(p, newline="", encoding="utf-8", errors="replace") as fh:
    rd = csv_reader = None
    import csv
    rd = csv.DictReader(fh)
    for r in rd:
        n += 1
        s = r.get("source", "")
        c[s] += 1
print("total_data_rows", n)
for k, v in c.most_common():
    print(f"  source={k!r:12s} {v}")
try:
    import h5py
    print("h5py", h5py.__version__)
except Exception as e:
    print("h5py MISSING", e)

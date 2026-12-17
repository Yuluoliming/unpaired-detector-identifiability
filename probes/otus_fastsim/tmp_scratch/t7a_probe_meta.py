import json, glob
for d in sorted(glob.glob(r"D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1/*/manifest.json")):
    m = json.load(open(d, encoding="utf-8"))
    sc = m.get("selection_counts", {})
    print(m["record_key"], "entries=", m["source"].get("tree_num_entries"),
          "events_read=", sc.get("n_events_read"), "genpart=", sc.get("n_genpart_objects"),
          "muon=", sc.get("n_muon_objects"), "rows=", m["n_rows"],
          "size=", m["total_size_bytes"])
v1 = json.load(open(r"D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json", encoding="utf-8"))
print("12353v1 rows", v1["n_rows"], "size", v1["total_size_bytes"], "shards", v1["n_shards"],
      "events", v1["source"].get("n_events_processed"))
print("12353v1 timing", v1["timing"])
for r in ["12354", "12355", "12356", "12357"]:
    doc = json.load(open("D:/otus_program_data/otus_fastsim/data_inventory/raw/record_%s.json" % r, encoding="utf-8"))
    f = doc["metadata"]["_files"][0]
    print(r, f["key"], f["size"], f["checksum"])
    md = doc["metadata"]
    print("  metadata keys:", sorted(md.keys()))
    for k in ("events", "n_events", "nevents"):
        if k in md:
            print("  ", k, md[k])

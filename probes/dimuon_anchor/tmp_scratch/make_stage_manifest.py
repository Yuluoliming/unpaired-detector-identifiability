import json
from pathlib import Path

src = json.loads((Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1" / "manifest.json").read_text(encoding="utf-8"))
stage = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\release_outputs\zenodo_staging")
dset = stage / "datasets" / "dimuon_pairs_v1"
dset.mkdir(parents=True, exist_ok=True)
(stage / "models").mkdir(parents=True, exist_ok=True)

manifest = {
    "name": "dimuon_pairs_v1",
    "description": "Opposite-sign muon pairs (pT > 3.5 GeV, |eta| < 2.4) from CMS Open "
                   "Data 2012 Run B/C DoubleMuParked, with the dimuon observables needed "
                   "for the kinematic-anchoring study.",
    "source": "CMS Open Data 2012 Run B/C DoubleMuParked (AOD parent records 6004 and 6030)",
    "source_record": "12341",
    "source_doi": "10.7483/OPENDATA.CMS.LVG5.QT81",
    "selection": src["selection"],
    "shards": src["shards"],
    "n_events": src["n_events"],
    "n_pairs": src["n_pairs"],
    "n_pairs_in_acceptance_before_os_cut": src["n_pairs_in_acceptance_before_os_cut"],
    "n_shards": src["n_shards"],
    "schema": "See data/schema.md in the release repository; every shard holds the same "
              "16 one-dimensional arrays, one entry per pair.",
}
(dset / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
print("wrote", dset / "manifest.json")
print("shard bytes", sum(s["n_pairs"] for s in manifest["shards"]))

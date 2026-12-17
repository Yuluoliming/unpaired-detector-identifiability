from pathlib import Path
texts = [
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/data/schema.md",
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/data/anchors_jpsi_v1.csv",
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/data/closure_v26_v1.csv",
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/scripts/00_fetch_data.py",
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/scripts/make_fixture.py",
    "D:/otus_program_data/dimuon_anchor/release_artifacts/data/fixture/manifest.json",
    "C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/zenodo_staging/zenodo_metadata.json",
    "C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/zenodo_staging/datasets/dimuon_pairs_v1/manifest.json",
    "C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/zenodo_staging/SHA256SUMS",
]
banned = ["C:\\", "AhrixMarin", "otus_rebirth", "/home/", "Users/", "@", "\u4e2d"]
for rel in texts:
    p = Path(rel)
    data = p.read_bytes()
    txt = data.decode("utf-8")
    nonascii = sorted({c for c in txt if ord(c) > 127})
    trailing = [i for i, line in enumerate(txt.splitlines(), 1) if line != line.rstrip()]
    crlf = b"\r\n" in data
    hits = [b for b in banned if b in txt]
    print(f"{rel}: bytes={len(data)} nonascii={nonascii[:8]} trailing_ws_lines={trailing[:5]} crlf={crlf} banned={hits}")

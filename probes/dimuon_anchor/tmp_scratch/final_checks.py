import hashlib, json
from pathlib import Path
stage = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\release_outputs\zenodo_staging")
json.loads((stage / "zenodo_metadata.json").read_text(encoding="utf-8"))
lines = []
total = 0
for p in sorted(stage.rglob("*")):
    if not p.is_file() or p.name == "SHA256SUMS":
        continue
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    total += p.stat().st_size
    lines.append(f"{h.hexdigest()}  {p.relative_to(stage).as_posix()}")
(stage / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
print("checksum files", len(lines), "bytes", total)
for rel in ["D:/otus_program_data/dimuon_anchor/release_artifacts/data/fixture/manifest.json",
            "C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/zenodo_staging/datasets/dimuon_pairs_v1/manifest.json",
            "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/data/schema.md"]:
    b = (Path(rel)).read_bytes()
    print(rel, "crlf", b"\r\n" in b, "bytes", len(b))

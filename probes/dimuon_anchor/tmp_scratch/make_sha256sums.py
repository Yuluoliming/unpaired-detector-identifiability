import hashlib
from pathlib import Path
stage = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\release_outputs\zenodo_staging")
man = stage / "datasets/dimuon_pairs_v1/manifest.json"
txt = man.read_bytes().decode("utf-8").replace("\r\n", "\n")
man.write_bytes(txt.encode("utf-8"))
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
print("files", len(lines), "bytes", total)

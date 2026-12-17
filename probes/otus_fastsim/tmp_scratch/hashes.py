
import hashlib, json
from pathlib import Path
root = Path(r"D:\otus_program_data\otus_fastsim\artifacts")
rows = []
for p in sorted(root.glob("*")):
    if p.is_file() and p.suffix in (".onnx", ".json", ".npz"):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rows.append((p.name, p.stat().st_size, h))
for name, size, h in rows:
    print(f"{name}\t{size}\t{h}")
d = json.loads(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_download.json").read_text(encoding="utf-8"))
print("\nJ5_download keys:", list(d.keys()))
print(json.dumps(d.get("summary"), indent=1)[:1200])

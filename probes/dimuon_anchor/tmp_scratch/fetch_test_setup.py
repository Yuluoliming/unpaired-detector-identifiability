import hashlib, shutil, zipfile
from pathlib import Path

t = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\archive\dimuon_anchor\tmp_fixture_trials\fetch_test")
shutil.rmtree(t, ignore_errors=True)
build = t / "build"
(build / "datasets" / "dimuon_pairs_v1").mkdir(parents=True)
(build / "models").mkdir(parents=True)
shutil.copyfile(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt"), build / "models" / "response_v26.pt")
shutil.copyfile(Path("C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/zenodo_staging/zenodo_metadata.json"), build / "zenodo_metadata.json")
shutil.copyfile(Path("C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/zenodo_staging/datasets/dimuon_pairs_v1/manifest.json"),
                build / "datasets" / "dimuon_pairs_v1" / "manifest.json")
(build / "datasets" / "dimuon_pairs_v1" / "part-0000.npz").write_bytes(b"fake shard for fetch test")
lines = []
for p in sorted(build.rglob("*")):
    if p.is_file():
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.relative_to(build).as_posix()}")
(build / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
zip_path = t / "deposit.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(build.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(build).as_posix())
print("zip", zip_path.stat().st_size, "entries", len(lines))

# corrupt copy for the failure test
bad = t / "bad"
shutil.copytree(build, bad)
(bad / "models" / "response_v26.pt").write_bytes(b"corrupted")
zip_path2 = t / "deposit_bad.zip"
with zipfile.ZipFile(zip_path2, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(bad.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(bad).as_posix())

# verify the real staging tree with the shipped verifier
import importlib.util
spec = importlib.util.spec_from_file_location("fetch", Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/scripts/00_fetch_data.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
n = mod.verify_checksums(Path("C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/zenodo_staging"))
print("staging verified files:", n)

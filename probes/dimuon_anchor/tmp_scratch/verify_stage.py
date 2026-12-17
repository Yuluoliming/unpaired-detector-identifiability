import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("fetch_mod", Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/scripts/00_fetch_data.py"))
mod = importlib.util.module_from_spec(spec)
sys.dont_write_bytecode = True
spec.loader.exec_module(mod)
n = mod.verify_checksums(Path("C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/release_outputs/zenodo_staging"))
print("verified", n, "files against SHA256SUMS")

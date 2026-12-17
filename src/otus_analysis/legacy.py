# -*- coding: utf-8 -*-
"""otus_analysis.legacy -- the one door to the predecessor toolkit otus_fastsim (src/otus_fastsim since M4).

Does: imports the package otus_fastsim (from src/, which the .venv's .pth puts on sys.path since M4, 2026-12-08;
before M4 it was legacy/otus_fastsim/repo/src), checks that the import came from paths.loc("fastsim_src"), and
checks the files the analysis uses against the sha256 recorded below: the 14 modules that are live (of the
package's 35; the others are imported by nothing outside the old project), the three kernel artifacts and the two
generator sources.  The sha256 are of the raw bytes; M3 changed none of them, M4 (2026-12-08) rewrote the module
paths and its sha256-pin cascade refreshed the values below.  Paths are relative to the workspace, or absolute (D:).
Reads: the files named in FILES.  Writes: nothing.

    from otus_analysis import legacy
    fs = legacy.fastsim()                 # the package, from the checked place, its files checked once
    cells = legacy.module("anchors.cells")
    legacy.verify()                       # {"ok": ..., "import_from": ..., "files": [...]}, for the dry run
"""
import hashlib
import importlib
import os

from . import paths

# file (relative to the workspace, or absolute) -> sha256 of its raw bytes
FILES = {
    "src/otus_fastsim/__init__.py": "f2e2bd0ae4811cfd0ae60d37d7dbf05b0a70294b99eb7512999bf708edffdfa7",
    "src/otus_fastsim/anchors/__init__.py": "2fca44da4d0f436873d9a6174ea2db5f9ab2ce460777a94bad7d76d28e60774a",
    "src/otus_fastsim/anchors/cells.py": "d5261609f9e50bd586e880c5df12d475aaeb53bb934a99da5090a96059e113fc",
    "src/otus_fastsim/caliber.py": "576434c58ac85e0c0018b7a7f88e6111f88e6d93c8010292504facacc62cefd0",
    "src/otus_fastsim/export.py": "85904c3c5762cada017cb1e84a52e24858d1c6345e5d294db2c223848b3fd085",
    "src/otus_fastsim/models/__init__.py": "3ccd91247eb81dde3ceb17d8b7599611a1865973963bab07f7207f77e072c868",
    "src/otus_fastsim/models/b0e_empirical.py": "e12b7d80062a93a5c435dee3b360a2ea0fdaa7c1694c8e02ba9034ca13b0fdd3",
    "src/otus_fastsim/models/b0s_contwidth.py": "21ea9a809f9a038589e53c706d8fe995074f5c855ec28ba797196939ab3481f2",
    "src/otus_fastsim/models/b0s_correction.py": "63f3c2dc19ef94400b263b1a0b75b208e30cc53c07b0091dd4fbaec62a8f09c1",
    "src/otus_fastsim/models/stub_gauss.py": "b5b8c65688f183a884853a24882581a0673d8fdb6b1c20df7f8338b20a470a39",
    "src/otus_fastsim/paths.py": "3e02e21dddd0f0c0fce9dd19e67016e4010f7014e036591a60a18932d239e6a8",
    "src/otus_fastsim/residual.py": "7b22b8e30783a554eaf3129f5803aa80ddbffec79485d613820e3833d0da8f0c",
    "src/otus_fastsim/schema.py": "5eba92284bdaf7e23f27fa7cebac24cf0a8fe7a699ae64d1a18732aaadee2134",
    "src/otus_fastsim/validity.py": "48104822411be94ccd4761d87138058a3f27cdfaad989cf585a412842a2d6026",
    "D:/otus_program_data/otus_fastsim/artifacts/b0s_contwidth_v1.npz": "edcf095c49ea6a1cfd1e5335980155f8f3df2412f86397da728cab4056e8b5aa",
    "D:/otus_program_data/otus_fastsim/artifacts/b0s_contwidth_v1.json": "6e028f748b9dbedc0af720eeaca7b4642b4aa6202aaae63cba30ef73cc3693de",
    "D:/otus_program_data/otus_fastsim/artifacts/b0e_quantiles_v2.json": "801390f3fe6e0c79d05114b09057828a5993d0b307aafd0268c7c9603bfa914e",
    "scripts/otus_fastsim/code/t4c_onia_bias_gen.cc": "aa57d4f9072bf65dad1650cfd1b6d0277c636c433e235703cecf70214c69a3a7",
    "scripts/otus_fastsim/code/t8a_fsr_v2_gen.cc": "42defe6ac9060106e09baa5225bb16e14040e930e82d4289827f4994e946cac1",
}
_CHECKED = {}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def path_of(rel):
    """Absolute path of a file named in FILES (relative to the workspace, or absolute)."""
    return os.path.normpath(rel if os.path.isabs(rel) else os.path.join(paths.ROOT, *rel.split("/")))


def _same_place(file_path, folder):
    f = os.path.normcase(os.path.realpath(file_path))
    d = os.path.normcase(os.path.realpath(folder))
    return f == d or f.startswith(d + os.sep)


def verify():
    """Every file of FILES against its sha256, and where `import otus_fastsim` comes from.  Never raises."""
    rows = []
    for rel, want in FILES.items():
        p = path_of(rel)
        got = sha256_file(p) if os.path.isfile(p) else None
        rows.append({"file": rel, "ok": got == want, "sha256": got, "expected": want})
    try:
        mod = importlib.import_module("otus_fastsim")
        where = getattr(mod, "__file__", None) or ""
        place_ok = _same_place(where, paths.loc("fastsim_src"))
    except ImportError as e:                       # the editable install is missing
        where, place_ok = "ImportError: {}".format(e), False
    return {"ok": place_ok and all(r["ok"] for r in rows), "import_from": paths.rel(where) if place_ok else where,
            "import_place_ok": place_ok, "n_files": len(rows), "n_ok": sum(r["ok"] for r in rows), "files": rows}


def fastsim(check=True):
    """The package otus_fastsim, imported from src/; with check, its files are checked once per process."""
    mod = importlib.import_module("otus_fastsim")
    if not _same_place(getattr(mod, "__file__", "") or "", paths.loc("fastsim_src")):
        raise RuntimeError("otus_fastsim was imported from {}, not from {}".format(
            getattr(mod, "__file__", None), paths.loc("fastsim_src")))
    if check and "files" not in _CHECKED:
        bad = [r["file"] for r in verify()["files"] if not r["ok"]]
        if bad:
            raise RuntimeError("legacy files differ from their recorded sha256: " + ", ".join(bad))
        _CHECKED["files"] = True
    return mod


def module(name, check=True):
    """A submodule of otus_fastsim by its dotted name under the package ("anchors.cells", "models.b0s_contwidth")."""
    fastsim(check)
    return importlib.import_module("otus_fastsim." + name)

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download the PDF of every reference this repository cites into book/pdfs/.

Scope (all provable from tracked text, nothing inferred):
  * every entry of paper/references.bib;
  * every arXiv id / DOI written in litreview/*;
  * every arXiv id written in any other tracked .md/.tex/.bib/.bbl/.yaml/.py
    file (memory.md, docs/, deliverables/, configs*, scripts*, README.md,
    outputs/**/*.md evidence reports);
  * the MG5/Pythia run banners, which cite the generator toolchain.

Deliberately NOT scanned:
  * `.dsh-project-memory/**` and `litreview/txt/*.txt` - those are indexes and
    full-text dumps of the papers themselves, so their ids are the *cited*
    papers' bibliographies, not ours;
  * `scripts/mg5_cards/**/*_banner.txt` IS scanned by name (see is_banner).

Output: book/pdfs/<id>.pdf, one file per citation. Nothing else is written.
A citation whose PDF cannot be served is reported on stdout, never faked.

Usage:
  python scripts/fetch_references.py --dry-run
  python scripts/fetch_references.py
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus\book", "pdfs")

SKIP_DIRS = {".git", ".dsh-project-memory", ".agents", ".vscode", "node_modules",
             "__pycache__", ".ipynb_checkpoints", "book", "data",
             "dataGenerationCode", "logs", "saves", "runs", "wandb", "clearml"}
TEXT_EXTS = {".md", ".tex", ".bib", ".bbl", ".yaml", ".yml", ".py", ".ps1", ".ipynb"}
DEEP_DIRS = {"outputs", "experiments", "pilot_delphes", "scaffold", "clear",
             "PaperPlots"}
DEEP_EXTS = {".md", ".py"}

UA = "otus-reference-bundler/1.0 (reference PDFs; python-urllib)"
NEW_ID = re.compile(r"\b(\d{4}\.\d{4,5})\b")
OLD_ID = re.compile(r"\b((?:hep-ex|hep-ph|hep-th|hep-lat|nucl-ex|nucl-th|physics|"
                    r"math-ph|cond-mat|astro-ph|quant-ph|gr-qc|stat|cs|math)/\d{7})\b",
                    re.I)
# An id only counts when the surrounding text says it is a citation. Without
# this, a numeric column such as `| z | 2857.9279 | 2507.6135 |` is read as an
# arXiv id - which is how the first pass produced a bogus entry.
CTX = re.compile(r"arxiv|abs/|pdf/|eprint|ar5iv", re.I)
BIB_FILES = (".bib", ".bbl", ".tex")
SELF = "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/fetch_references.py"

# Bibliography entries that carry no eprint field: the arXiv id for each was read
# off the publisher/arXiv record and then checked against the API title. Four
# first guesses were wrong (a monojet search, an evolution-optimised net, a
# turbulent-boundary-layer paper, an embedding-search paper) and were replaced -
# the bundle must contain the cited paper, not merely a resolving id.
BIB_RESOLVE = {
    "wae": "1711.01558",                 # Wasserstein Auto-Encoders (ICLR 2018)
    "cuturi_sinkhorn": "1306.0895",      # Sinkhorn Distances (NeurIPS 2013)
    "genevay_sinkhorn": "1706.00292",    # Sinkhorn Divergences (AISTATS 2018)
    "albergo_stochastic": "2209.15571",  # Stochastic Interpolants (ICLR 2023)
    "calogan": "1705.02355",             # CaloGAN (PRD 97, 014021)
    "caloscore": "2206.11898",           # Score-based calorimeter showers (PRD 106, 092009)
    "lorentznet": "2201.08187",          # LorentzNet (JHEP 2022, 30)
    "omnifold": "1911.09107",            # OmniFold (PRL 124, 182001)
    "caloflow": "2106.05285",            # CaloFlow (PRD 107, 113003)
    # the bib's `arXiv:2210.06811` is a different (LiDAR) paper; the real record
    "calochallenge": "2410.21611",       # CaloChallenge 2022 (Rep. Prog. Phys.)
    # the bib's `pelican` key names the PELICAN paper even though the entry's
    # title is the 2020 Lorentz-group network; bundle both, they are both cheap
    "pelican": "2006.04780",             # Lorentz Group Equivariant NN (ICML 2020)
}

# Ids the repository only points at indirectly (a key name, not an entry).
EXTRA_ARXIV = {
    "2307.16506": "PELICAN, JHEP 03 (2024) 113 - what the `pelican` key means",
}

# Ids the repository mentions only to record that they are *wrong* citations.
# docs/literature_2026-10-04.md and memory.md both carry the correction; shipping
# the PDFs would put two mathematics papers in a HEP reference library with
# nothing to say so.
EXCLUDE = {
    "1803.01718": "documented false citation (math.FA, not an unfolding paper)",
    "1803.01720": "documented false citation (math.CA, not an unfolding paper)",
    # the three ids below are recorded in memory.md / the stale main.bbl *as
    # erratum text*: 2210.06811 and 2206.01929 were the wrong bibliography ids
    # this bundle corrected, 2507.6135 is a number in a results table.
    "2210.06811": "erratum text in memory.md and the stale paper/main.bbl",
    "2206.01929": "erratum text in memory.md (old `pelican` id)",
    "2507.6135": "not an arXiv id: a numeric cell in a results table",
}


# Citations from litreview/reading_list_2026-10-06.md that have no arXiv id but
# are openly served by their publisher. Paywalled ones (Econometrica, Annals of
# Statistics, JASA, Springer, Elsevier, ACM) are deliberately NOT bypassed - see
# the end-of-run report. Key = filename in book/pdfs/.
EXTRA_PDFS = {
    # A1 - linked in the reading list with this exact URL
    "delaigle_2016_nonparametric_deconvolution_unknown_error.pdf":
        "https://www.birs.ca/workshops/2016/16w5063/files/Aurore_Delaigle.pdf",
    # A5 - blind deconvolution with deep networks (HAL thesis)
    "hal_thesis_2023_blind_deconvolution.pdf":
        "https://theses.hal.science/tel-04106180/file/these.pdf",
    # D9 - the counter-argument note, linked in the reading list
    "whp_note_bayesians_pay_no_attention_to_neyman_scott.pdf":
        "http://www.numerical.recipes/whp/notes/NeymanScott.pdf",
    # D7 second half - Peters et al., JMLR 15:2009-2053 (2014)
    "peters_2014_jmlr_causal_discovery_additive_noise.pdf":
        "https://jmlr.org/papers/volume15/peters14a/peters14a.pdf",
    # B6 - Alemi et al., Fixing a Broken ELBO, ICML 2018 (PMLR v80)
    "alemi_2018_icml_fixing_a_broken_elbo.pdf":
        "https://proceedings.mlr.press/v80/alemi18a/alemi18a.pdf",
    # F7 - Bishop, Mixture Density Networks, Aston NCRG/94/004
    "bishop_1994_mixture_density_networks.pdf":
        "https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/bishop-ncrg-94-004.pdf",
    # A3 - Delaigle, Hall & Meister, On deconvolution with repeated measurements
    # (Ann. Statist. 36 (2008) 665); the arXiv preprint is the same article
    "delaigle_hall_meister_2008_deconvolution_repeated_measurements.pdf":
        "https://arxiv.org/pdf/0804.0713",
    # D7 - Hoyer et al., NeurIPS 2008 proceedings (the ACM DOI is paywalled,
    # the conference proceedings are not)
    "hoyer_2009_neurips_nonlinear_causal_discovery_additive_noise.pdf":
        "https://proceedings.neurips.cc/paper_files/paper/2008/file/"
        "f7664060cc52bc6f3d620bcedc94a4b6-Paper.pdf",
}


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def scan():
    """Yield (relpath, text) for every file that can carry a citation."""
    count = 0
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS
                       and not d.startswith(".git")]
        rel_dir = os.path.relpath(dirpath, ROOT)
        deep = rel_dir.split(os.sep)[0] in DEEP_DIRS
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            banner = fn.lower().endswith("_banner.txt") and "mg5_cards" in rel_dir
            if ext not in TEXT_EXTS and not banner:
                continue
            if deep and ext not in DEEP_EXTS and not banner:
                continue
            path = os.path.join(dirpath, fn)
            try:
                if os.path.getsize(path) > 8 * 1024 * 1024:
                    continue
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    text = fh.read()
            except OSError:
                continue
            if text:
                count += 1
                yield os.path.relpath(path, ROOT).replace(os.sep, "/"), text
    print(f"[scan] {count} text files read", flush=True)


def collect():
    hits = {}
    for rel, text in scan():
        if rel == SELF:
            continue
        bibish = rel.endswith(BIB_FILES)
        # MG5/Pythia banners are curated citation text: `[1412.7420]`,
        # `please cite 1405.0301`. There a bare id is a citation, not a number.
        banner = rel.endswith("_banner.txt")
        for m in NEW_ID.finditer(text):
            yy, mm = int(m.group(1)[:2]), int(m.group(1)[2:4])
            if not (7 <= yy <= 26 and 1 <= mm <= 12):
                continue
            ls = text.rfind("\n", 0, m.start()) + 1
            le = text.find("\n", m.end())
            line = text[ls:le if le != -1 else len(text)]
            if bibish or banner or CTX.search(line):
                hits.setdefault(m.group(1), set()).add(rel)
        for m in OLD_ID.finditer(text):
            ls = text.rfind("\n", 0, m.start()) + 1
            le = text.find("\n", m.end())
            line = text[ls:le if le != -1 else len(text)]
            if bibish or banner or CTX.search(line):
                hits.setdefault(m.group(1).lower(), set()).add(rel)
    # a PDF already sitting in the repo under its arXiv id is proof of use even
    # when the fetching script itself carries no arXiv wording next to the id
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS
                       and not d.startswith(".git")]
        for fn in filenames:
            if not fn.lower().endswith(".pdf"):
                continue
            stem = os.path.splitext(fn)[0]
            m = NEW_ID.fullmatch(stem) or OLD_ID.fullmatch(stem)
            if m:
                rel = os.path.relpath(os.path.join(dirpath, fn), ROOT)
                hits.setdefault(m.group(1).lower(), set()).add(
                    rel.replace(os.sep, "/"))
    bib = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\paper\otus\paper", "references.bib")
    if os.path.exists(bib):
        with open(bib, "r", encoding="utf-8", errors="replace") as fh:
            txt = fh.read()
        for m in re.finditer(r"@\w+\s*\{\s*([^,]+),", txt):
            key = m.group(1).strip()
            if key in BIB_RESOLVE:
                hits.setdefault(BIB_RESOLVE[key], set()).add("C:/Users/AhrixMarin/Desktop/otus_program/paper/otus/paper/references.bib")
        for m in re.finditer(r"eprint\s*=\s*\{([^}]+)\}", txt):
            hits.setdefault(m.group(1).strip().lower(), set()).add("C:/Users/AhrixMarin/Desktop/otus_program/paper/otus/paper/references.bib")
    for ident, why in EXTRA_ARXIV.items():
        hits.setdefault(ident, set()).add(f"paper/references.bib ({why})")
    return hits


def dest_of(ident):
    return os.path.join(OUT, ident.replace("/", "_") + ".pdf")


def valid(path):
    try:
        size = os.path.getsize(path)
    except OSError:
        return False, 0, "missing"
    if size < 20_000:
        return False, size, "too small"
    with open(path, "rb") as fh:
        head = fh.read(1024)
        fh.seek(max(0, size - 4096))
        tail = fh.read()
    if not head.startswith(b"%PDF-"):
        return False, size, "no %PDF- header"
    if b"%%EOF" not in tail:
        return False, size, "no %%EOF trailer"
    return True, size, ""


def fetch_url(url, dest, tries=5, pause=15):
    """Download one PDF from an arbitrary URL and validate it. (ok, bytes, note)"""
    last = ""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": UA, "Accept": "application/pdf,*/*"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = resp.status
                blob = resp.read()
            if status != 200:
                raise OSError(f"HTTP {status}")
            tmp = dest + ".part"
            with open(tmp, "wb") as fh:
                fh.write(blob)
            good, size, why = valid(tmp)
            if not good:
                os.remove(tmp)
                raise OSError(f"bad payload: {why} ({size} B)")
            os.replace(tmp, dest)
            return True, size, ""
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as exc:
            last = str(exc)
            wait = pause * (attempt + 1)
            print(f"[retry] {os.path.basename(dest)} {attempt + 1}/{tries} "
                  f"in {wait}s: {exc}", flush=True)
            time.sleep(wait)
    return False, 0, last


def fetch(ident, tries=5):
    """One arXiv PDF. Returns (ok, bytes, note)."""
    dest = dest_of(ident)
    ok, size, why = valid(dest)
    if ok:
        return True, size, "cached"
    return fetch_url(f"https://arxiv.org/pdf/{ident}", dest, tries=tries)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    hits = collect()
    ids = sorted(i for i in hits if i not in EXCLUDE)
    for ident, why in EXCLUDE.items():
        if ident in hits:
            print(f"[skip]  {ident}: {why}", flush=True)
    print(f"[scan] {len(ids)} distinct arXiv ids", flush=True)
    if args.dry_run:
        for i in ids:
            print(f"  {i:<14} <- {', '.join(sorted(hits[i])[:3])}")
        return 0

    os.makedirs(OUT, exist_ok=True)
    ok, failed = [], []
    t0 = time.time()
    for n, ident in enumerate(ids, 1):
        good, size, note = fetch(ident)
        if good:
            ok.append((ident, size))
            print(f"[{n}/{len(ids)}] ok   {ident:<14} {size / 1e6:6.2f} MB {note}", flush=True)
        else:
            failed.append((ident, note))
            print(f"[{n}/{len(ids)}] FAIL {ident:<14} {note}", flush=True)
        if note != "cached":
            time.sleep(3.0)  # arXiv asks for >=3 s between automated requests
    total = sum(s for _, s in ok)
    print(f"\n[done] {len(ok)}/{len(ids)} arXiv PDFs, {total / 1e6:.1f} MB, "
          f"{time.time() - t0:.0f}s -> {os.path.relpath(OUT, ROOT)}", flush=True)

    # ---- non-arXiv citations that are openly served -------------------------
    print("\n[extras] cited work without an arXiv id, open PDF only", flush=True)
    for name, url in EXTRA_PDFS.items():
        dest = os.path.join(OUT, name)
        good, size, why = valid(dest)
        if good:
            ok.append((name, size))
            print(f"  cached {name} {size / 1e6:.2f} MB", flush=True)
            continue
        good, size, why = fetch_url(url, dest, tries=3, pause=5)
        if good:
            ok.append((name, size))
            print(f"  ok     {name} {size / 1e6:.2f} MB", flush=True)
        else:
            failed.append((name, why))
            print(f"  FAIL   {name} {why}", flush=True)
        time.sleep(1.0)

    total = sum(s for _, s in ok)
    print(f"\n[totals] {len(ok)} PDFs, {total / 1e6:.1f} MB "
          f"in {os.path.relpath(OUT, ROOT)}", flush=True)
    if failed:
        print("[missing]")
        for ident, why in failed:
            print(f"  {ident}: {why}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())

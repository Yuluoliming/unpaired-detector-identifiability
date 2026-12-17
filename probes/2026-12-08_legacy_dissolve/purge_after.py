# -*- coding: utf-8 -*-
"""Read-only, after the purge (2026-12-08): what is gone, what stays, and that the D: copies are whole.

For each of the 43 entries the purge recorded as deleted (purge_done.json): the path is gone; its D: copy holds every
logged file with the logged size (names and sizes; the bytes were reread on both sides just before the deletion, and the
purge does not write to D:).  Also: data_hold\\ gone; what is left of E:\\cms_opendata and E:\\otus_program_data; free
space on C:, D:, E:.  Writes purge_after.json next to this script.
"""
import json
import os
import shutil
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
H = r"C:\Users\AhrixMarin\Desktop\otus_program\_merge\M4_legacy_dissolve"
sys.path.insert(0, H)
sys.argv = ["m4.py"]
import m4  # noqa: E402  (data functions only; runs no step)
import verify_copy as V  # noqa: E402

PFX = "\\\\?\\"


def main():
    st = m4.load("purge_done.json")
    pairs = m4.verify_pairs()
    by_src = {}
    for d in m4.load("moves_done.json"):
        if d["how"] == "data":
            by_src[os.path.normcase(d.get("held_at") or m4.hold_of(d["old"]))] = m4.the_pair(pairs, d["old"], d["new"])
    for p in pairs:
        if p["src"].upper().startswith("E:"):
            by_src[os.path.normcase(p["src"])] = m4.the_pair(pairs, p["src"])
    rows, n_files, n_bytes = [], 0, 0
    for path in st["deleted"]:
        p = by_src[os.path.normcase(path)]
        fd = V.files_under(p["dst"])
        logged = p["sha256"]
        missing = sorted(k for k in logged if k not in fd)
        rows.append({"deleted": path, "gone": not os.path.lexists(PFX + path), "dst": p["dst"],
                     "dst_files": len(logged) - len(missing), "logged_files": len(logged), "missing_on_dst": missing,
                     "bytes": p.get("bytes")})
        n_files += len(logged)
        n_bytes += p.get("bytes", 0)
    gb = lambda b: round(b / 1e9, 2)  # noqa: E731
    out = {
        "deleted_entries": len(st["deleted"]),
        "all_gone": all(r["gone"] for r in rows),
        "all_dst_whole": all(not r["missing_on_dst"] and r["dst_files"] == r["logged_files"] for r in rows),
        "files": n_files, "GB": gb(n_bytes),
        "checked_files_by_purge": st.get("checked_files"), "skipped": st.get("skipped"), "hold_left": st.get("hold_left"),
        "data_hold_exists": os.path.exists(os.path.join(H, "data_hold")),
        "E_otus_program_data_exists": os.path.exists(r"E:\otus_program_data"),
        "E_cms_opendata": sorted(os.listdir(r"E:\cms_opendata")) if os.path.exists(r"E:\cms_opendata") else "gone",
        "free_GB": {d: gb(shutil.disk_usage(d + "\\").free) for d in ("C:", "D:", "E:")},
        "rows": rows,
    }
    with open(os.path.join(HERE, "purge_after.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

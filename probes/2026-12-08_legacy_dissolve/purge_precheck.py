# -*- coding: utf-8 -*-
"""Read-only, before the purge: is every source purge would delete physically distinct from its D: copy?

For each of the 43 todo entries (38 parked C: units, 5 E: sources): the path purge deletes, its D: copy, the volume
serial (st_dev) of each, whether the path or any parent up to the drive root is a reparse point (junction/symlink), and
os.path.samefile on one file from each side.  Also lists the top level of E:\\otus_program_data and E:\\cms_opendata.
Deletes nothing, runs no m4 step (m4 is imported for its data functions only).
"""
import json
import os
import stat
import sys

sys.stdout.reconfigure(encoding="utf-8")
H = r"C:\Users\AhrixMarin\Desktop\otus_program\_merge\M4_legacy_dissolve"
sys.path.insert(0, H)
sys.argv = ["m4.py"]
import m4  # noqa: E402
import verify_copy as V  # noqa: E402

RP = stat.FILE_ATTRIBUTE_REPARSE_POINT
PFX = "\\\\?\\"


def reparse_chain(p):
    """the path itself or a parent that is a reparse point"""
    hits = []
    cur = p
    while True:
        try:
            st = os.lstat(PFX + cur)
            if st.st_file_attributes & RP:
                hits.append(cur)
        except OSError as ex:
            hits.append("lstat failed: %s (%s)" % (cur, ex.__class__.__name__))
        parent = os.path.dirname(cur)
        if parent == cur or len(parent) <= 3:
            break
        cur = parent
    return hits


def one_file(root):
    if os.path.isfile(PFX + root):
        return root
    for d, _, fs in os.walk(PFX + root):
        if fs:
            return os.path.join(d, fs[0])[len(PFX):]
    return None


pairs = m4.verify_pairs()
todo = []
for d in m4.load("moves_done.json"):
    if d["how"] == "data":
        todo.append((d.get("held_at") or m4.hold_of(d["old"]), m4.the_pair(pairs, d["old"], d["new"])))
for p in pairs:
    if p["src"].upper().startswith("E:"):
        todo.append((p["src"], m4.the_pair(pairs, p["src"])))

rows, bad = [], []
for path, p in todo:
    dst = p["dst"]
    r = {"delete": path, "dst": dst}
    r["delete_exists"] = os.path.lexists(PFX + path)
    r["dst_exists"] = os.path.lexists(PFX + dst)
    r["dev_delete"] = os.stat(PFX + path).st_dev if r["delete_exists"] else None
    r["dev_dst"] = os.stat(PFX + dst).st_dev if r["dst_exists"] else None
    r["reparse_delete"] = reparse_chain(path)
    r["reparse_dst"] = reparse_chain(dst)
    f = one_file(path)
    if f:
        rel = "" if f == path else f[len(path) + 1:]
        g = dst + ("\\" + rel if rel else "")
        r["samefile"] = os.path.samefile(PFX + f, PFX + g) if os.path.exists(PFX + g) else "no twin"
    else:
        r["samefile"] = "no file"
    r["under_hold_or_E"] = (path.lower().startswith(m4.HOLD.lower() + "\\") or path.upper().startswith("E:\\"))
    r["delete_is_not_D"] = not path.upper().startswith("D:")
    r["n_logged"] = len(p["sha256"])
    ok = (r["delete_exists"] and r["dst_exists"] and r["dev_delete"] != r["dev_dst"] and not r["reparse_delete"]
          and not r["reparse_dst"] and r["samefile"] is False and r["under_hold_or_E"] and r["delete_is_not_D"])
    r["ok"] = ok
    rows.append(r)
    if not ok:
        bad.append(r)

print("todo entries", len(todo), "; ok", sum(r["ok"] for r in rows), "; bad", len(bad))
print("volume serials: C:", os.stat("C:\\").st_dev, "D:", os.stat("D:\\").st_dev, "E:", os.stat("E:\\").st_dev)
for r in bad:
    print("BAD", json.dumps(r, ensure_ascii=False))
for top in (r"E:\otus_program_data", r"E:\cms_opendata"):
    print(top, "top level:", sorted(os.listdir(top))[:60], "...")
    print("  files_under count:", len(V.files_under(top)) if top.endswith("data") else "n/a")
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "purge_precheck.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)

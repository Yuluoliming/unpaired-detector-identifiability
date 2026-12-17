import pathlib
# 1) paper: state the out-of-sample ratio explicitly
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = r"""Of the
24 held-out slices 13 close within 10\%."""
if old not in s:
    old = r"""of the 24 held-out slices 13 close within 10\%"""
    new = r"""of the 24 held-out slices 13 close within $10\%$ (13/24)"""
else:
    new = r"""Of the
24 held-out slices 13 close within $10\%$ (13/24)."""
if old in s:
    s = s.replace(old, new, 1)
    print("paper: out-of-sample ratio added")
else:
    print("paper: pattern not found, will patch the caption instead")
    old2 = r"""and all of $\Upsilon(1S)$ --- 13 close within 10\%."""
    if old2 in s:
        s = s.replace(old2, r"""and all of $\Upsilon(1S)$ --- 13 of 24 close within $10\%$.""", 1)
        print("paper: caption patched")
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")

# 2) audit: consistent formatting for the floor and the seed list
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py")
t = q.read_text(encoding="utf-8")
t = t.replace('''          f"{sc['all_cells']['sigma_weakest']:.1e}",''',
              '''          f"{sc['all_cells']['sigma_weakest']:.1e}".replace("e-0", "e-"),''')
t = t.replace('''    check("seed pass counts", ", ".join(map(str, sd["pass_counts"])), "seed_scatter")''',
              '''    check("seed pass counts",
          ", ".join(map(str, sd["pass_counts"])) , "seed_scatter")''')
q.write_text(t, encoding="utf-8", newline="\n")
print("audit formatting adjusted")

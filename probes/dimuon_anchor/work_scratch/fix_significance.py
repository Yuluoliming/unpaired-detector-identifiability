import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = ("reported as a boundary: 22 of 36 development slices close within $10\\%$, 28 at\n"
       "$2\\sigma$, and the held-out $\\Upsilon(1S)$ median ratio is $1.005$.")
new = ("reported as a boundary. The boundary is not a slice count --- that number moves\n"
       "between 13 and 27 of 36 as the tail budget varies, so it cannot carry the claim.\n"
       "What is stable is the peak position, which matches the data to $7\\times10^{-5}$ in\n"
       "relative terms, and the held-out $\\Upsilon(1S)$ median ratio of $1.005$.")
assert old in s, "significance text not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("significance paragraph updated")

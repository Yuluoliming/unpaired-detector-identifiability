import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = p.read_text(encoding="utf-8")
anchor = "from ml.zprior import load as load_prior  # noqa: E402"
assert anchor in s
s = s.replace(anchor, anchor + "\nfrom plots.style import C  # noqa: E402", 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("imported C")

import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = p.read_text(encoding="utf-8")
old = """    fig = plt.figure(figsize=(11.0, 5.0))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[2.7, 1.0], hspace=0.08,
                  wspace=0.24)"""
new = """    fig = plt.figure(figsize=(14.4, 5.0))
    gs = GridSpec(2, len(REGIONS), figure=fig, height_ratios=[2.7, 1.0],
                  hspace=0.08, wspace=0.30)"""
assert old in s, "gridspec anchor missing"
s = s.replace(old, new)
p.write_text(s, encoding="utf-8", newline="\n")
print("gridspec now uses len(REGIONS) columns")

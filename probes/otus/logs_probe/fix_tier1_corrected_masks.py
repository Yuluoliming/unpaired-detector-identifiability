from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/tier1_corrected.py")
t = p.read_text(encoding="utf-8")

# build x masks alongside z masks
old = '''    cells = T1.load_cells()
    for cell in cells:
        region = cell["region"]
        z_values = np.asarray(arrays[region]["z_test"], dtype=np.float64)
        pt_m, eta_m = T1.muon_kinematics(z_values)
        pair_pt, pair_eta = pt_m.mean(axis=1), eta_m.mean(axis=1)
        mask = (
            (pair_eta >= cell["eta_low"]) & (pair_eta < cell["eta_high"])
            & (pair_pt >= cell["pt_low"]) & (pair_pt < cell["pt_high"])
        )
        cell["mask"] = mask'''
new = '''    cells = T1.load_cells()
    x_masses = {region: ladder.mass8(np.asarray(arrays[region]["x_test"], dtype=np.float64))
                for region in ("jpsi", "z")}
    x_kinematics = {}
    for region in ("jpsi", "z"):
        pt_m, eta_m = T1.muon_kinematics(np.asarray(arrays[region]["x_test"], dtype=np.float64))
        x_kinematics[region] = (pt_m.mean(axis=1), eta_m.mean(axis=1))
    for cell in cells:
        region = cell["region"]
        z_values = np.asarray(arrays[region]["z_test"], dtype=np.float64)
        pt_m, eta_m = T1.muon_kinematics(z_values)
        pair_pt, pair_eta = pt_m.mean(axis=1), eta_m.mean(axis=1)
        mask = (
            (pair_eta >= cell["eta_low"]) & (pair_eta < cell["eta_high"])
            & (pair_pt >= cell["pt_low"]) & (pair_pt < cell["pt_high"])
        )
        cell["mask"] = mask
        x_pt, x_eta = x_kinematics[region]
        cell["mask_x"] = (
            (x_eta >= cell["eta_low"]) & (x_eta < cell["eta_high"])
            & (x_pt >= cell["pt_low"]) & (x_pt < cell["pt_high"])
        )
        cell["x_mass"] = x_masses[region]'''
assert old in t
t = t.replace(old, new, 1)

# use the x mask / cached masses in the background loop
old = '''        values = ladder.mass8(np.asarray(arrays["jpsi"]["x_test"], dtype=np.float64))[cell["mask"]]
        low, high = T1.WINDOW["jpsi"]
        values = values[(values >= low) & (values <= high)]'''
new = '''        values = cell["x_mass"][cell["mask_x"]]
        low, high = T1.WINDOW["jpsi"]
        values = values[(values >= low) & (values <= high)]'''
assert old in t
t = t.replace(old, new, 1)

p.write_text(t, encoding="utf-8")
print("fixed x masks")

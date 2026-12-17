from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_width_ladder.py")
t = p.read_text(encoding="utf-8")
old = """        "within_std_rms_gev": float(np.sqrt(np.mean(within_std**2))),"""
new = """        "within_std_rms_gev": float(np.sqrt(np.mean(within_std**2))),
        "within_variance_mean_gev2": float(np.mean(within_std**2)),"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("ladder stats extended")

p = Path("scripts_joint/structured_shape_feasibility.py")
t = p.read_text(encoding="utf-8")
old = """            stats = ladder.within_z_stats(matrix)
            result[region] = {"within_std_gev": stats["within_std_mean_gev"],
                              "within_robust_gev": stats["within_robust_median_gev"]}"""
new = """            stats = ladder.within_z_stats(matrix)
            result[region] = {
                "within_std_gev": stats["within_std_mean_gev"],
                "within_variance_gev2": stats["within_variance_mean_gev2"],
                "within_robust_gev": stats["within_robust_median_gev"],
            }"""
assert old in t
t = t.replace(old, new, 1)
old = """            variance_contributions["jpsi"][eta_bin, pt_regime] = measured["jpsi"]["within_std_gev"] ** 2
            variance_contributions["z"][eta_bin, pt_regime] = measured["z"]["within_std_gev"] ** 2"""
new = """            variance_contributions["jpsi"][eta_bin, pt_regime] = measured["jpsi"]["within_variance_gev2"]
            variance_contributions["z"][eta_bin, pt_regime] = measured["z"]["within_variance_gev2"]"""
assert old in t
t = t.replace(old, new, 1)
old = """        ("jpsi", measured_unit["jpsi"]["within_std_gev"]),
        ("z", measured_unit["z"]["within_std_gev"]),"""
new = """        ("jpsi", float(np.sqrt(measured_unit["jpsi"]["within_variance_gev2"]))),
        ("z", float(np.sqrt(measured_unit["z"]["within_variance_gev2"]))),"""
assert old in t
t = t.replace(old, new, 1)
old = """    deviations = {
        region: measured[region]["within_std_gev"] / targets[region] - 1.0 for region in REGIONS
    }"""
new = """    deviations = {
        region: float(np.sqrt(measured[region]["within_variance_gev2"])) / targets[region] - 1.0
        for region in REGIONS
    }"""
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("feasibility patched to variance convention")

from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/kernel_pt_law_validation.py")
t = p.read_text(encoding="utf-8")
old = '''    historical_cells = [
        {
            "region": cell.get("region"),
            "eta_range": cell.get("eta_range"),
            "pt_range": cell.get("pt_range"),
            "mean_pt": cell.get("mean_pt_gev", cell.get("mean_pt")),
            "sigma_logpt": cell.get("sigma_logpt"),
            "sigma_res_mev": cell.get("sigma_res_physical_gev", cell.get("sigma_res_gev")),
            "n_cms": cell.get("n_cms"),
            "n_prior": cell.get("n_prior"),
        }
        for cell in historical_cells
    ]'''
new = '''    historical_cells = [
        {
            "region": cell.get("region"),
            "eta_range": "{0:.1f}-{1:.1f}".format(*cell.get("eta_range", [float("nan")] * 2)),
            "pt_range": "{0:.0f}-{1:.0f}".format(*cell.get("pt_range", [float("nan")] * 2)),
            "mean_pt": cell.get("mean_pt", float("nan")),
            "sigma_logpt": cell.get("sigma_logpt_physical", cell.get("sigma_logpt", float("nan"))),
            "sigma_res_mev": cell.get("sigma_res_physical", float("nan")),
            "n_cms": cell.get("n_cms"),
            "n_prior": cell.get("n_prior"),
        }
        for cell in historical_cells
    ]'''
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("historical cell mapping fixed")

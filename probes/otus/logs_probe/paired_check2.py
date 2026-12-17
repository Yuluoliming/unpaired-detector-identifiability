import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale_paired/history.json")
d = json.loads(p.read_text()); print("epochs", len(d), "last", d[-1].get("global_epoch"))
tr = d[-1].get("train") or {}
ss = tr.get("structured_scale"); print("scale:", ss and [round(v,4) for v in ss["decoder"]["values"]])
print("paired loss:", tr.get("paired_calibration_loss"), "weighted:", tr.get("paired_calibration_weighted"), "pairs:", tr.get("paired_calibration_pairs"))
print("paired sigma mean:", tr.get("paired_calibration_sigma_mean"), "delta std:", tr.get("paired_calibration_delta_std"))

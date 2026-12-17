import json, pathlib
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale_paired/history.json").read_text())
print("final scale:", d[-1]["train"]["structured_scale"]["decoder"]["values"])
print("paired loss final:", d[-1]["train"].get("paired_calibration_loss"))
print("paired sigma mean final:", d[-1]["train"].get("paired_calibration_sigma_mean"))
print("delta std final:", d[-1]["train"].get("paired_calibration_delta_std"))

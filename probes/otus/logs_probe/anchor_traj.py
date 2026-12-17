import json, pathlib
d = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale_anchor/history.json").read_text())
for row in d:
    tr = row.get("train") or {}
    if any("jpsi_width_anchor_ratio" in k for k in tr):
        print("ep", row.get("global_epoch"),
              "s=%.4f" % (tr["structured_scale"]["decoder"]["values"][0] if "structured_scale" in tr else float("nan")),
              "jpsi_ratio=%.3f" % tr.get("jpsi_width_anchor_ratio", float("nan")),
              "z_ratio=%.3f" % tr.get("z_width_anchor_ratio", float("nan")),
              "jpsi_loss=%.5f" % tr.get("jpsi_width_anchor_loss", float("nan")))

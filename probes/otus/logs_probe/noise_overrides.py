import json
cfg = json.loads(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_J_structscale/config.resolved.json", encoding="utf-8").read())
print(json.dumps(cfg["model"]["decoder_noise_overrides"], indent=1)[:2500])
print("\nholdout:", json.dumps(cfg.get("holdout"), indent=1)[:600])
print("\nprior_components:", json.dumps(cfg.get("prior_components"), indent=1)[:800])

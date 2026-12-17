import json, pathlib
for p in sorted(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint").glob("Run_H_kneeAmpTrain_s*/history.json")):
    d = json.loads(p.read_text())
    print(p.parent.name, "rows", len(d), "epoch", d[-1].get("global_epoch"))
for p in sorted(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint").glob("Run_H_kneeAmpTrain_s*/joint_evaluation.json")):
    print("evaluation written:", p.parent.name)

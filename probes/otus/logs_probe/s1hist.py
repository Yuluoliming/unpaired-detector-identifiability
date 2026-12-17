import json, datetime
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeAmpTrain_s1/history.json"))
for r in d:
    print(r.get("global_epoch"), r.get("seconds"), r.get("train_loss"), r.get("eval_loss"))

import csv, numpy as np
pt=[]
for r in csv.DictReader(open(r"D:/otus_program_data/dimuon_anchor/fsr_qed_generator_samples/qed_full_partial.csv")):
    if r["source"]=="jpsi" and r["pt"]:
        pt.append(float(r["pt"]))
pt=np.array(pt)
print(len(pt), np.isnan(pt).sum(), np.nanmin(pt), np.nanmax(pt), np.quantile(pt,[1/3,2/3]))

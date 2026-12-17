import csv
bad=0; n=0
for r in csv.DictReader(open(r"D:/otus_program_data/dimuon_anchor/fsr_qed_generator_samples/qed_full_partial.csv")):
    n+=1
    if r.get("pt") in (None,"") or r.get("source") is None:
        bad+=1
        if bad<4: print("BAD", n, r)
print("rows",n,"bad",bad)

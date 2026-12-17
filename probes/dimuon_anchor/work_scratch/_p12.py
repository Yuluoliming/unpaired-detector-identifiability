
import json
arms=[("0.02","v29_ftail002"),("0.04","v29_ftail004"),("0.06","v26_meanlim"),("0.08","v29_ftail008")]
rows=[]
for ft,d in arms:
    j=json.load(open(f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{d}/hist_validation.json"))
    op=j["overall_primary"]
    rows.append({"f_tail":ft,"arm":d,"pass":op["n_pass"],"n":op["n_bins"],"checkpoint":j["checkpoint"],"generated_utc":j["generated_utc"]})
    print(ft,d,op["n_pass"],op["n_bins"],j["checkpoint"],j["generated_utc"])
passes=[r["pass"] for r in rows]
out={"band":0.10,"rows":rows,"spread":max(passes)-min(passes),
 "delivered_checkpoint":"neural_response_v26_meanlim.pt",
 "delivered_arm":"f_tail=0.06 (v26_meanlim)",
 "reading":"the tail fraction is the only hyperparameter chosen after seeing results; all four arms are no-Z; the 0.06 arm is the delivered checkpoint. Spread across the sweep is reported against the reference-fluctuation band shift of eight slices."}
json.dump(out,open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/tail_sweep.json","w"),indent=1)
print("spread",out["spread"])

import json,sys
sys.stdout.reconfigure(encoding="utf-8")
root=sys.argv[1]
for l in ["psi2S","Y1S","Y2S","Y3S"]:
    d=json.load(open(f"{root}/{l}_selfchecks.json")); c=json.load(open(f"{root}/{l}_counts.json"))
    print(l,"entered N/Nnp/B",c["N"]["entered"],c["B"]["entered"],"read",c["N"]["read"],"secs",round(d["seconds"]))
    print(" C5",{v:(d["C5"][v]["lower_ok"],d["C5"][v]["upper_ok"],d["C5"][v]["total_le_sumw"]) for v in("Nnp","B")},"C8",d["C8"]["N_and_Nnp_equal_entered"],{v:(round(d["C8"][v]["sum_h0"],3),round(d["C8"][v]["sum_h1"],3)) for v in("N","Nnp","B")})
    for p,R in d["per_part_checks"].items():
        c1=R["C1"];c2=R["C2"]
        fail=[]
        if not(c1["opp_sign_ok"] and c1["pos1_ok"] and c1["gpt_eq_pt"] and c1["r_ge_m2"] and c1["r_below_m2_not_exact"]==0):fail.append("C1")
        if not(c2["good_equal"] and c2["rows_equal"] and c2["b_equal"] and c2["max_rel_mass"]<1e-12 and max(c2["max_rel_pp"],c2["max_rel_pn"])<1e-12 and max(c2["hist_Nnp_vs_B_max_rel"])<1e-12):fail.append("C2")
        if max(max(v) for v in R["C3"].values())>1e-12:fail.append("C3")
        c4=R["C4"]
        if not all(c4[k] for k in("ones_N_equals_Nnp","table_in_0_1","N0_le_Nnp0","N1_le_Nnp1")):fail.append("C4")
        if max(R["C6"][k]["max_rel"] for k in R["C6"])>1e-9:fail.append("C6")
        c7=R["C7"]
        if not all(v for k,v in c7.items() if isinstance(v,bool)):fail.append("C7")
        print("  ",p,"fail:",fail,"goodfalse N %.3g B %.3g"%(c1["share_good_false_N"],c1["share_good_false_B"]),"C2 max",max(c2["max_rel_pp"],c2["max_rel_pn"],c2["max_rel_mass"]),"C3 max",max(max(v) for v in R["C3"].values()),"C6 max",max(R["C6"][k]["max_rel"] for k in R["C6"]),"n_invalid_r",c1["n_invalid_r"],"cosd",c7["cosd_N_minmax"])

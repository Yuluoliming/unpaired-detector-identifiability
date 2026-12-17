import json
for f in ["fit_report_v26_withz","fit_report_v30z_fsr","fit_report_v30_noz_ctl"]:
    d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/"+f+".json",encoding="utf-8")); print("==",f)
    for k,v in d.items():
        if isinstance(v,(int,float,str,bool,type(None))): print(k,"=",v)
    for k,v in d.items():
        if isinstance(v,list): print(k,"list",len(v),json.dumps(v[:2])[:300])
        elif isinstance(v,dict): print(k,"dict keys",list(v.keys())[:12])

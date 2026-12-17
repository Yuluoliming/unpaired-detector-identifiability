import json, sys
sys.stdout.reconfigure(encoding="utf-8")
rep=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_old_repro.json",encoding="utf-8"))
new=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json",encoding="utf-8"))
def old_map(region):
    return {(c["ieta"], c["ipt"]): c for c in rep["cells"][region]}
print("### Z")
om=old_map("z")
for lab in ["e0_p3","e0_p4","e1_p3","e1_p4","e2_p3","e2_p4","e3_p3","e3_p4"]:
    ieta=int(lab[1]); ipt=int(lab[4]); o=om.get((ieta,ipt)); nm=new["cells"][lab]["nominal"]["params"]
    omu = o.get("mu"); osg=o.get("sigma"); ochi=o.get("chi2_ndf")
    print("| %s | %d/%d | %.1f | %.1f | %.2f | %.1f | %.1f | %.2f | %+.1f | %+.1f%% |" % (lab,ieta,ipt,
        omu*1000 if omu is not None else float("nan"), osg*1000 if osg is not None else float("nan"),
        ochi if ochi is not None else float("nan"),
        nm["mu"]*1000, nm["sigma"]*1000, new["cells"][lab]["nominal"]["chi2_ndf"],
        (nm["mu"]-omu)*1000 if omu is not None else float("nan"),
        100*(nm["sigma"]-osg)/osg if osg else float("nan")))
print("extra old z cells:")
for (ie,ip),o in sorted(om.items()):
    if ip<3 and "mu" in o:
        print("  (%d,%d) mu=%.1f sigma=%.1f chi2ndf=%.2f usable=%s"%(ie,ip,o["mu"]*1000,o["sigma"]*1000,o["chi2_ndf"],o["usable"]))
print()
print("### Upsilon")
om=old_map("ups1s")
for lab,info in sorted(new["cells"]["ups1s"].items(), key=lambda kv:(kv[1]["ieta"],kv[1]["ipt"])):
    ieta=info["ieta"]; ipt=info["ipt"]; o=om.get((ieta,ipt)); nm=info["nominal"]["params"]
    omu=o.get("mu") if o else None; osg=o.get("sigma") if o else None
    print("| %s | %d/%d | %s | %s | %s | %.1f | %.1f | %.2f | %s | %s |" % (lab,ieta,ipt,
        ("%.1f"%(omu*1000)) if omu is not None else "-",
        ("%.1f"%(osg*1000)) if osg is not None else "-",
        ("%.2f"%o["chi2_ndf"]) if o and "chi2_ndf" in o else "-",
        nm["mu_1S"]*1000, nm["sigma_1S"]*1000, info["nominal"]["chi2_ndf"],
        ("%+.1f"%((nm["mu_1S"]-omu)*1000)) if omu is not None else "-",
        ("%+.1f%%"%(100*(nm["sigma_1S"]-osg)/osg)) if osg else "-"))

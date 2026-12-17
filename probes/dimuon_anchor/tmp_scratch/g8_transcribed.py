import json, shutil
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\provenance\transcribed.json"
shutil.copyfile(p, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results\provenance\transcribed.v1.json")
d = json.load(open(p, encoding="utf-8"))
keep = ["per_cell_fwhm_over_sigma", "mass_window_low", "mass_window_high", "pythia_version"]
q = {k: d["quantities"][k] for k in keep}
d["quantities"] = q
d["note"] = ("Values that cannot be recomputed from released artifacts. Each entry preserves the original note path, the exact source line, and the transcribed flag. Quantities that were recomputed in the round-6 provenance pass are recorded in results/provenance/power.json, nuisance_pass_spread.json, peak_shift_vertex.json and truth_band.json instead. Source lines are stored as JSON strings; the public export escapes non-ASCII characters.")
with open(p, "w", encoding="utf-8", newline="\n") as f:
    json.dump(d, f, indent=1, ensure_ascii=False)
    f.write("\n")
print("kept", list(q), "bytes", len(open(p,"rb").read()))

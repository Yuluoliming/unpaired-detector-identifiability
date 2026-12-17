import shutil, sys
from pathlib import Path
import yaml

P = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml")
shutil.copy2(P, P.with_name(P.name + ".bak_g5"))
d = yaml.safe_load(P.read_text(encoding="utf-8"))
q = d["quantities"]

def repoint(name, file, path, description=None):
    e = q[name]
    e["source"] = {"kind": "json", "file": file, "path": path}
    e.pop("transcribed", None)
    if description:
        e["description"] = description
    return e

repoint("power_delta", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/power.json", ["delta"],
        "pass-probability difference resolvable at 80 percent power")
repoint("power_slices", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/power.json", ["slices"],
        "slices needed at 80 percent power")
repoint("nuisance_pass_spread", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/nuisance_pass_spread.json", ["value"],
        "max minus min pass count over the four f_tail nuisance arms")
repoint("peak_shift_vertex_mev", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/peak_shift_vertex.json", ["value"],
        "peak position deficit from the highest 1 MeV histogram bin, MeV")
repoint("truth_band_low_pct", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/truth_band.json", ["low_pct"],
        "lower edge of the central 68 percent pT-shift band, percent")
repoint("truth_band_high_pct", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/truth_band.json", ["high_pct"],
        "upper edge of the central 68 percent pT-shift band, percent")
repoint("truth_band_confidence_pct", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/truth_band.json", ["confidence_pct"],
        "confidence level of the quoted pT-shift band, percent")

# per_cell remains text-only: record why without changing its source.
q["per_cell_fwhm_over_sigma"]["note"] = (
    "kept transcribed: no per-cell 19-cell FWHM/sigma table is stored in the released "
    "artifacts; the 12-cell W3 table gives 0.991 (raw) and 0.900 (residual), and the "
    "19-cell raw-histogram maximum-bin method is unstable for the seven lowest-count cells"
)

P.write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=False, width=120), encoding="utf-8")
print("wrote", P, P.stat().st_size)
for name in ("power_delta", "power_slices", "nuisance_pass_spread", "peak_shift_vertex_mev",
             "truth_band_low_pct", "truth_band_high_pct", "truth_band_confidence_pct",
             "per_cell_fwhm_over_sigma"):
    print(name, q[name].get("source"), "transcribed=", q[name].get("transcribed"))

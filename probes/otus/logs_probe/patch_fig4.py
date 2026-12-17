from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
old = """    data = json.loads(source.read_text(encoding="utf-8"))
    runs = data.get("runs") if isinstance(data, dict) else data
    rows = []
    entries = runs if isinstance(runs, list) else list(runs.values())
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = entry.get("run") or entry.get("run_name") or "?"
        ratio = entry.get("ratio")
        if ratio is None:
            priors = entry.get("priors", {})
            for prior_name in ("continuumReweighted", "ckkwl_independent"):
                block = priors.get(prior_name) if isinstance(priors, dict) else None
                if isinstance(block, dict) and "signal_sigma_over_cms_mev" in block:
                    ratio = block["signal_sigma_over_cms_mev"]
                    break
        if ratio is not None:
            rows.append((str(name), float(ratio)))"""
new = """    data = json.loads(source.read_text(encoding="utf-8"))
    runs = data.get("runs") if isinstance(data, dict) else data

    def ratio_of(entry: dict) -> float | None:
        if not isinstance(entry, dict):
            return None
        if entry.get("ratio") is not None:
            return float(entry["ratio"])
        priors = entry.get("priors", {})
        for prior_name in ("continuumReweighted", "ckkwl_independent"):
            block = priors.get(prior_name) if isinstance(priors, dict) else None
            if isinstance(block, dict) and "signal_sigma_over_cms_mev" in block:
                return float(block["signal_sigma_over_cms_mev"])
        return None

    rows = []
    if isinstance(runs, dict):
        for name, entry in runs.items():
            ratio = ratio_of(entry)
            if ratio is not None:
                rows.append((str(name).replace("Run_H_kneeAmpTrain_", ""), ratio))
    else:
        for entry in runs or []:
            ratio = ratio_of(entry)
            if ratio is not None:
                rows.append((str(entry.get("run") or entry.get("run_name") or "?")
                             .replace("Run_H_kneeAmpTrain_", ""), ratio))
    reference_path = (bc.RESULTS_ROOT / "seed_robustness" / "_validation_ref1701"
                      / "readout_Run_H_kneeAmpTrain.json")
    if reference_path.exists():
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        ratio = ratio_of(reference)
        if ratio is not None:
            rows.append(("ref(1701)", ratio))"""
assert old in t
t = t.replace(old, new)
t = t.replace('    labels = [r[0].replace("Run_H_kneeAmpTrain_", "").replace("Run_H_kneeAmpTrain", "ref") for r in rows]',
              '    labels = [r[0] for r in rows]')
t = t.replace("    axis.set_ylabel(\"Upsilon 1S peak sigma / CMS 84.42 MeV\")",
              "    axis.set_ylabel(\"Upsilon 1S peak sigma / CMS 84.42 MeV\")\n    lows = min(values); highs = max(values)\n    axis.set_ylim(min(0.60, lows - 0.05), max(0.90, highs + 0.03))")
p.write_text(t, encoding="utf-8")
print("patched fig4 parser")

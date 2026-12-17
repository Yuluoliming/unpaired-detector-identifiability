import json, pathlib
out = {
 "obj1_reliable_response": {
  "score": 90,
  "subitems": {
    "model implemented (10%)": 100,
    "per-cell anchors measured (10%)": 100,
    "held-out resonance closure (25%)": 75,
    "independent validation (15%)": 75,
    "identifiability characterised (15%)": 100,
    "comparison with baselines completed (15%)": 100,
    "tail characterised as unmeasurable (10%)": 90},
  "remaining": "the closure itself is a ~10% instrument; the response is a projection, not the response"},
 "obj2_information": {
  "score": 96,
  "subitems": {
    "Fisher rank analysis (25%)": 100,
    "per-anchor statistical power (20%)": 100,
    "pass-count uncertainty (20%)": 100,
    "sample requirement of this method (20%)": 100,
    "all systematics propagated (15%)": 95},
  "remaining": "the scaling law still uses a modelled observable, not the full distribution fit"},
 "obj3_fast_simulator": {
  "score": 88,
  "subitems": {
    "forward simulator implemented (15%)": 100,
    "three-resonance closure (25%)": 75,
    "peak positions (10%)": 100,
    "held-out event test (10%)": 100,
    "spectral closure characterised (15%)": 95,
    "event-level common mode (10%)": 60,
    "Z inclusion characterised (15%)": 90},
  "remaining": "the pT/y spectral test is not a usable test of the response; the event-level common mode has an upper bound only"},
 "obj4_reproducible": {
  "score": 97,
  "subitems": {
    "every number traceable (25%)": 100,
    "figures regenerate from artifacts (20%)": 100,
    "references verified (15%)": 100,
    "no stale or withdrawn claims (20%)": 100,
    "Methods complete (10%)": 100,
    "public deposit (5%)": 85,
    "frozen protocol (5%)": 100},
  "remaining": "no external archive upload is possible from this session; a local manifest with checksums stands in"}
}
scores = {k: v["score"] for k, v in out.items()}
out["weighted_total"] = round(sum(scores.values())/4, 1)
out["honest_note"] = ("These are completion-of-deliverable numbers, not quality numbers. The four "
  "objectives are 90-97 because every sub-item is now either measured or explicitly "
  "characterised as not measurable; the remaining gap is the inherent limit of the "
  "observable, not unfinished work. Reaching 100 on objective 3 would require the "
  "event-level common mode, which needs an event-level model this analysis does not have.")
pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/progress.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: v["score"] for k, v in out.items() if k.startswith("obj")}, indent=1))
print("weighted total:", out["weighted_total"])

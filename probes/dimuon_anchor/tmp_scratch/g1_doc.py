from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tables/make_table1.py')
t=p.read_text(encoding='utf-8')
old='''The eight rows come from three result files, all read at run time:

* identity, constant, the no-eta fit, the anchor lookup and the delivered
  network histogram row are in results/ml/baseline_benchmark.json table;
* the family soft row and the same-estimator network soft row are in
  results/ml/same_estimator_rerun.json benchmark_table;
* the family histogram row is in results/ml/family_hist_benchmark.json
  (stage 06 runs that fit before this script).
'''
new='''The eight rows come from these result files, all read at run time:

* identity, constant, the no-eta fit, the anchor lookup and the delivered
  network histogram row are in results/ml/baseline_benchmark.json table;
* the family soft and histogram rows are in
  results/ml/protocol_matched_benchmark.json table1_family (the matched
  five-seed protocol; stage 06 runs it before this script), with
  results/ml/same_estimator_rerun.json benchmark_table and
  results/ml/family_hist_benchmark.json as the fallback when the matched
  file is absent;
* the same-estimator network soft row is in
  results/ml/same_estimator_rerun.json benchmark_table.
'''
assert old in t
p.write_text(t.replace(old,new),encoding='utf-8')
print('ok')

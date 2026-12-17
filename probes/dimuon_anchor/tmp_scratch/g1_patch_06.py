from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/scripts/06_tables.py')
t=p.read_text(encoding='utf-8')
t=t.replace('''    family_hist_benchmark   -> ml/family_hist_benchmark.json
    rerun_same_estimator    -> ml/same_estimator_rerun.json
    make_table1             -> paper/tables/benchmark.tex        (Table I)
''','''    family_hist_benchmark   -> ml/family_hist_benchmark.json
    rerun_same_estimator    -> ml/same_estimator_rerun.json
    rochester_baseline_matched -> ml/protocol_matched_benchmark.json (Table I family rows)
    make_table1             -> paper/tables/benchmark.tex        (Table I)
''')
t=t.replace('''rerun_same_estimator is not optional: make_table2 and make_tables_round5 load
its JSON.  family_hist_benchmark supplies the family histogram row of Table I.
''','''rerun_same_estimator is not optional: make_table2 and make_tables_round5 load
its JSON.  rochester_baseline_matched refits the five-parameter family on the
same 12 cells, loss and reconstructed-kinematics binning as the network, with
five seeds; make_table1 reads its representative-seed rows for Table I when the
file is present.  family_hist_benchmark supplies the archived estimator values.
''')
t=t.replace('''    ml/family_hist_benchmark.json, ml/same_estimator_rerun.json,
''','''    ml/family_hist_benchmark.json, ml/same_estimator_rerun.json,
    ml/protocol_matched_benchmark.json,
''')
t=t.replace('''    ap.add_argument("--paper-tables", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="run the Table III/IV generators and make_tables_round5 "
                         "(they assert exact paper counts; disable for fixture runs)")
''','''    ap.add_argument("--paper-tables", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="run the Table III/IV generators and make_tables_round5 "
                         "(they assert exact paper counts; disable for fixture runs)")
    ap.add_argument("--matched-benchmark", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="refit the five-parameter family with the matched protocol "
                         "before Table I (default: on with --paper-tables, off otherwise)")
''')
t=t.replace('''    ml = out / "ml"
''','''    ml = out / "ml"
    ml.mkdir(parents=True, exist_ok=True)
''')
t=t.replace('''    _run("make_table1", [], env)
''','''    run_matched = (args.matched_benchmark if args.matched_benchmark is not None
                   else args.paper_tables)
    if run_matched:
        _run("rochester_baseline_matched",
             ["--seeds", "11,12,13,14,15", "--maxiter", "500", "--n-truth", "60000",
              "--out", str(ml / "protocol_matched_benchmark.json")], env)
        _print_artifact(ml / "protocol_matched_benchmark.json")
    else:
        print("skip: rochester_baseline_matched (--no-matched-benchmark); "
              "make_table1 falls back to the archived family rows", file=sys.stderr)

    _run("make_table1", [], env)
''')
p.write_text(t,encoding='utf-8')

d=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/docs/reproduce.md')
t=d.read_text(encoding='utf-8')
t=t.replace('''| 06 | \`scripts/06_tables.py\` | benchmark/closure tables and the CSV + LaTeX provenance files; runs \`rochester_baseline\`, \`baseline_benchmark\`, \`family_hist_benchmark\`, \`rerun_same_estimator\`, \`make_table1\`, \`make_table2\`, and with --paper-tables also \`make_table_z\`, \`make_table_cells\`, \`make_tables_round5\` |''','''| 06 | \`scripts/06_tables.py\` | benchmark/closure tables and the CSV + LaTeX provenance files; runs \`rochester_baseline\`, \`baseline_benchmark\`, \`family_hist_benchmark\`, \`rerun_same_estimator\`, \`rochester_baseline_matched\`, \`make_table1\`, \`make_table2\`, and with --paper-tables also \`make_table_z\`, \`make_table_cells\`, \`make_tables_round5\` |''')
t=t.replace('''\`ml/same_estimator_rerun.json\`, \`paper/tables/benchmark.tex\`''','''\`ml/same_estimator_rerun.json\`, \`ml/protocol_matched_benchmark.json\`, \`paper/tables/benchmark.tex\`''')
t=t.replace('''\`rerun_same_estimator\` -> \`make_table1\` (Table I) -> \`make_table2\` (Table II).''','''\`rerun_same_estimator\` -> \`rochester_baseline_matched\` -> \`make_table1\` (Table I) ->
\`make_table2\` (Table II).  \`rochester_baseline_matched\` refits the analytic family on
the same 12 cells, loss and reconstructed-kinematics binning as the network, with
five seeds (11-15); \`make_table1\` uses its representative-seed rows for Table I when
the file is present, and falls back to the archived estimator rows otherwise.''')
t=t.replace('''* \`06_tables.py --n-resample 20000 --no-paper-tables --min-data 5000\`;''','''* \`06_tables.py --n-resample 20000 --no-paper-tables --min-data 5000\` (the fixture
  skips \`rochester_baseline_matched\`, which needs the full-data anchor set);''')
d.write_text(t,encoding='utf-8')
print('ok')

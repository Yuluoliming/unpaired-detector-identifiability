import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/simulate.py")
s = p.read_text(encoding="utf-8")

s = s.replace('    "pass_rate": _pass_rate_text(),', '    "pass_rate": None,  # filled in at call time from the checkpoint being run')

s = s.replace('        print(json.dumps(VALIDATION_SUMMARY, indent=1))',
'''        summary = dict(VALIDATION_SUMMARY)
        # provenance: the stored validation belongs to ONE checkpoint. Reporting
        # it next to a different checkpoint would silently mis-state the scope.
        summary["pass_rate"] = _pass_rate_text(Path(args.ckpt).name)
        summary["checkpoint"] = Path(args.ckpt).name
        print(json.dumps(summary, indent=1))''')

s = s.replace('def _pass_rate_text() -> str:',
              'def _pass_rate_text(ckpt_name: str | None = None) -> str:')
s = s.replace('''    o = d["overall_primary"]''',
'''    stored = d.get("checkpoint")
    warn = ""
    if ckpt_name is not None and stored != ckpt_name:
        warn = (f"[WARNING: this validation was produced for {stored}, not for "
                f"{ckpt_name}; re-run validate_hist.py with the checkpoint you "
                f"intend to quote] ")
    o = d["overall_primary"]''')
s = s.replace('''    return (f"{o['n_pass']}/{o['n_bins']} slices within "
            f"{int(d['tolerance'] * 100)}% ({med_txt})")''',
'''    return (warn + f"{o['n_pass']}/{o['n_bins']} slices within "
            f"{int(d['tolerance'] * 100)}% ({med_txt})")''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched provenance check")

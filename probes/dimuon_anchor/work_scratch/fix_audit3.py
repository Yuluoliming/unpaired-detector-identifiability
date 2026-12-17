import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/audit_paper_numbers.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    check("out-of-sample count",
          f"{s['out_of_sample']['pass']}/{s['out_of_sample']['n']}", "corrected_split")''',
'''    check("out-of-sample count",
          f"{s['out_of_sample']['pass']} of {s['out_of_sample']['n']}", "corrected_split")''')
s = s.replace('''    check("seed pass counts",
          ", ".join(map(str, sd["pass_counts"])) , "seed_scatter")''',
'''    c = sd["pass_counts"]
    check("seed pass counts",
          ", ".join(map(str, c[:-1])) + " and " + str(c[-1]), "seed_scatter")''')
p.write_text(s, encoding="utf-8", newline="\n")
import ast; ast.parse(s)
print("audit expectations aligned with the paper's wording")

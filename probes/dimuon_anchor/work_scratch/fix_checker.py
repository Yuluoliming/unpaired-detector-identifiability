"""Two parsing bugs in the package checker.

1. \\graphicspath{{a/}{b/}{c/}} -- the regex [^}]* stopped at the first group, so only one
   root was searched and three figures in the others were reported missing. They exist.
2. Artifact names in the paper are written with escaped underscores (file\\_name.json), so
   the pattern results/ml/*.json matched nothing and the manifest cross-check was vacuous.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/package_check.py")
s = p.read_text(encoding="utf-8")

s = s.replace(
    '''gp = re.search(r"\\\\graphicspath\\{([^}]*)\\}", tex)
roots = [p.strip("{}") for p in gp.group(1).split("}{")] if gp else ["figures/"]''',
    '''gp = re.search(r"\\\\graphicspath\\{((?:\\{[^}]*\\})+)\\}", tex)
roots = re.findall(r"\\{([^}]*)\\}", gp.group(1)) if gp else ["figures/"]''')

s = s.replace(
    '''cited = re.findall(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/[\\w/\\-\\.]+\\.json", tex)''',
    '''clean = tex.replace("\\\\_", "_")
cited = re.findall(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/[\\w/\\-\\.]+\\.json", clean)''')

p.write_text(s, encoding="utf-8", newline="\n")
print("checker regexes fixed")

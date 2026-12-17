import io
p = "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/l5_fulltext.py"
s = io.open(p, encoding="utf-8").read()
s = s.replace("import lit_api as api", "import requests\nimport lit_api as api")
s = s.replace("api.requests.get(", "requests.get(")
io.open(p, "w", encoding="utf-8").write(s)
print("patched")

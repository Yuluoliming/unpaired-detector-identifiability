import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/wsl/install_pythia.sh")
s = p.read_text(encoding="utf-8")
s = s.replace('for v in 8312 8313 8314 8311; do', 'for v in 8318 8317 8316 8312; do')
s = s.replace('url="https://pythia.org/download/pythia83/pythia${v}.tgz"',
              'url="https://pythia.org/releases/pythia83/pythia${v}.tgz"')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched:", [l for l in s.splitlines() if "pythia.org" in l])

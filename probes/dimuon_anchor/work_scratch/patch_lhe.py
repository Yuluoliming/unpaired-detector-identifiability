import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/wsl/run_lhe_pythia.sh")
s = p.read_text(encoding="utf-8")
s = s.replace('LHE="$HOME/hep/mg5_runs/z_smoke/Events/run_01/unweighted_events.lhe.gz"',
'''LHE_GZ="$HOME/hep/mg5_runs/z_smoke/Events/run_01/unweighted_events.lhe.gz"
LHE=/tmp/z_mg5_events.lhe
# Pythia's LHE reader wants plain text; Beams:LHEF does not transparently gunzip.
if [ ! -s "$LHE" ]; then
  gunzip -c "$LHE_GZ" > "$LHE" || { echo "GUNZIP FAILED"; exit 4; }
fi
ls -lh "$LHE"''')
s = s.replace('ls -lh "$LHE"\n/tmp/lhe_to_prior', '/tmp/lhe_to_prior')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: gunzip before reading")

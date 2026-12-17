#!/usr/bin/env bash
# Patch the run card (value = key format!) and launch Z -> mu+ mu- with the
# Pythia 8 shower. This is the "Madgraph + Pythia" chain, not either alone.
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
RUN="$HOME/hep/mg5_runs/z_smoke"
PY8="$HOME/hep/pythia8"
RC="$RUN/Cards/run_card.dat"
export PYTHIA8DATA="$PY8/share/Pythia8/xmldoc"
export PYTHIA8="$PY8"

[ -f "$RC" ] || { echo "missing $RC"; exit 2; }

echo "=== patch run card (value comes FIRST) ==="
# no lepton cuts: we want the truth prior, cuts are applied later by the analysis
sed -i -E 's/^ *[0-9.eE+-]+ *= *nevents /100000 = nevents /'  "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *ptl /0.0 = ptl /'            "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *etal /5.0 = etal /'          "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *drll /0.0 = drll /'          "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *mmll /50.0 = mmll /'         "$RC"
grep -nE 'nevents|pdlabel|ptl |etal |drll |mmll ' "$RC" | head -10

echo "=== launch with the Pythia 8 shower ==="
cat > /tmp/mg5_launch_z.txt <<'EOF'
set automatic_html_opening False
set notification_center False
set shower PYTHIA8
launch /home/ahrixmarin/hep/mg5_runs/z_smoke -f
EOF
cd "$MG" || exit 3
timeout 5400 ./bin/mg5_aMC /tmp/mg5_launch_z.txt 2>&1 | tail -40

echo "=== LHE / HepMC produced? ==="
ls -lh "$RUN/Events/" 2>/dev/null | head
echo DONE

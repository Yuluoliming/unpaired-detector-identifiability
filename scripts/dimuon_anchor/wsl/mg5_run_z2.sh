#!/usr/bin/env bash
# The shower is a run_card parameter, not a `set` option. Add it and relaunch.
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
RUN="$HOME/hep/mg5_runs/z_smoke"
PY8="$HOME/hep/pythia8"
RC="$RUN/Cards/run_card.dat"
export PYTHIA8DATA="$PY8/share/Pythia8/xmldoc"
export PYTHIA8="$PY8"

echo "=== does the run card already mention shower? ==="
grep -n -i 'shower' "$RC" || echo "  (no shower line -> must add one)"

if ! grep -qi '= *shower' "$RC"; then
  echo "=== insert 'PYTHIA8 = shower' after the beam-energy block ==="
  awk 'BEGIN{done=0}
       {print}
       /ebeam2/ && !done { print "  PYTHIA8 = shower ! shower program to use (MG5 matrix element + Pythia 8 shower)"; done=1 }
      ' "$RC" > "$RC.new" && mv "$RC.new" "$RC"
fi
grep -n -i 'shower' "$RC" | head -5

echo "=== confirm the other settings survived ==="
grep -nE 'nevents|pdlabel|ptl |etal |drll |mmll ' "$RC" | head -8

echo "=== launch ==="
cat > /tmp/mg5_launch_z2.txt <<'EOF'
set automatic_html_opening False
set notification_center False
launch /home/ahrixmarin/hep/mg5_runs/z_smoke -f
EOF
cd "$MG" || exit 3
timeout 5400 ./bin/mg5_aMC /tmp/mg5_launch_z2.txt 2>&1 | tail -30
echo "=== products ==="
ls -lh "$RUN/Events/" 2>/dev/null | head
echo DONE

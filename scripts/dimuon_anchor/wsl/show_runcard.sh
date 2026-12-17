#!/usr/bin/env bash
# Show the real MG5 run_card format so the patching can target it correctly.
RC="$HOME/hep/mg5_runs/z_smoke/Cards/run_card.dat"
echo "=== first 20 lines ==="
head -20 "$RC"
echo
echo "=== lines for the settings we care about ==="
grep -nE 'nevents|pdlabel|lhaid|ptl |etal|drll|mmll|ebeam' "$RC" | head -25
echo
echo "=== shower-related keys in me5_configuration ==="
grep -nE 'shower|pythia' "$HOME/hep/mg5amcnlo/input/mg5_configuration.txt" | head -20
echo DONE

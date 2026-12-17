#!/usr/bin/env bash
# Prepare the Z -> mu+ mu- run: Pythia 8 shower, built-in NNPDF, no lepton cuts.
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
RUN="$HOME/hep/mg5_runs/z_smoke"
PY8="$HOME/hep/pythia8"
[ -d "$RUN" ] || { echo "no process dir; run mg5_smoke.sh first"; exit 2; }

echo "=== current relevant run_card settings ==="
grep -nE '^\s*(nevents|pdlabel|lhaid|ptl|etal|drll|mmll|ebeam|shower|partonlevel)' \
     "$RUN/Cards/run_card.dat" | head -30

echo "=== set pythia8_path in the MG5 configuration ==="
CFG="$MG/input/mg5_configuration.txt"
if grep -q '^#\? *pythia8_path' "$CFG"; then
  sed -i "s|^#\? *pythia8_path.*|pythia8_path = $PY8|" "$CFG"
else
  echo "pythia8_path = $PY8" >> "$CFG"
fi
grep -n 'pythia8_path' "$CFG"

echo "=== patch the run card ==="
RC="$RUN/Cards/run_card.dat"
sed -i -E 's/^(\s*)nevents\s*=.*/\1nevents = 200000/'                 "$RC"
sed -i -E 's/^(\s*)pdlabel\s*=.*/\1pdlabel = nn23lo1/'                "$RC"
sed -i -E "s/^(\s*)lhaid\s*=.*/\1# lhaid disabled: using the built-in set/" "$RC"
sed -i -E 's/^(\s*)ptl\s*=.*/\1ptl = 0.0/'                            "$RC"
sed -i -E 's/^(\s*)etal\s*=.*/\1etal = 5.0/'                          "$RC"
sed -i -E 's/^(\s*)drll\s*=.*/\1drll = 0.0/'                          "$RC"
sed -i -E 's/^(\s*)mmll\s*=.*/\1mmll = 50.0/'                         "$RC"
grep -nE '^\s*(nevents|pdlabel|# lhaid|ptl|etal|drll|mmll)' "$RC" | head -12

echo "=== pythia8 card present? ==="
ls "$RUN/Cards/" | grep -i -E 'pythia|shower' || echo "  (MG5 writes it during launch)"
echo "PYTHIA8DATA=$PY8/share/Pythia8/xmldoc"
ls "$PY8/share/Pythia8/xmldoc/Index.xml" >/dev/null 2>&1 && echo "  PYTHIA8 data OK"
echo DONE

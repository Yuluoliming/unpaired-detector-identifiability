#!/usr/bin/env bash
# Which Pythia settings control QED (photon) radiation in the shower?
P="$HOME/hep/pythia8/share/Pythia8/xmldoc"
echo "=== settings whose name mentions photon / QED radiation ==="
grep -rhoE 'name="[A-Za-z0-9]+:[A-Za-z0-9()\[\]+._/-]*(Photon|QED|ISR|FSR)[A-Za-z0-9()\[\]+._/-]*"' "$P"/*.xml 2>/dev/null \
  | sed 's/name="//; s/"$//' | sort -u | head -30
echo
echo "=== the paragraph around QED radiation in the shower docs ==="
grep -l -i 'QED' "$P"/*.xml 2>/dev/null | head -5
echo
for f in $(grep -l -i 'photon radiation\|QED radiation' "$P"/*.xml 2>/dev/null | head -3); do
  echo "--- $f"
  grep -i -B2 -A4 'photon radiation\|QED radiation' "$f" | head -20
done

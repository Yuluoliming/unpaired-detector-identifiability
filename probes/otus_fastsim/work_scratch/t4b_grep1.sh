#!/bin/bash
X=~/hep/pythia8/share/Pythia8/xmldoc
echo "=== ParticleDecays.xml: all setting names ==="
grep -o 'name="[^"]*"' $X/ParticleDecays.xml
echo "=== grep -i radiation in all xmldoc ==="
grep -ril "radiation" $X | head -20

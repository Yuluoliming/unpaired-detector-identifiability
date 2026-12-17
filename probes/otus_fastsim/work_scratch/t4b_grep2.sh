#!/bin/bash
X=~/hep/pythia8/share/Pythia8/xmldoc
echo "=== ParticleDecays:FSRinDecays block ==="
grep -n -B3 -A18 'FSRinDecays' $X/ParticleDecays.xml
echo
echo "=== TimelikeShowers mentions of decay photon radiation ==="
grep -n -i -B3 -A10 'FSRinDecays\|radiation in decay\|decay.*photon radiation' $X/TimelikeShowers.xml | head -80
echo
echo "=== all QEDshower keys ==="
grep -o 'name="[^"]*QED[^"]*"' $X/*.xml | sort -u

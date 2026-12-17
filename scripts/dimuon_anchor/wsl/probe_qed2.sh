#!/usr/bin/env bash
P="$HOME/hep/pythia8/share/Pythia8/xmldoc"
echo "=== QEDshower* settings and their defaults ==="
grep -rhoE '<flag name="[^"]*QEDshower[^"]*" default="[a-z]+"' "$P"/*.xml 2>/dev/null | sed 's/<flag //' | sort -u
echo
echo "=== the documentation paragraph for the lepton QED shower ==="
grep -h -A12 'QEDshowerByL' "$P"/TimeShower.xml 2>/dev/null | head -30

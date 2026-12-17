#!/bin/bash
P=/home/ahrixmarin/hep/pythia8
echo "=== probe head (flags) ==="
/tmp/t4_onia_probe 100 2>/dev/null | head -25
echo
echo "=== Random settings from xmldoc ==="
grep -hoE '<(mode|flag|parm) name="Random:[^"]*" default="[^"]*"' $P/share/Pythia8/xmldoc/*.xml | sort -u
echo
echo "=== QEDshower defaults from xmldoc ==="
grep -hoE '<flag name="[^"]*QEDshower[^"]*" default="[a-z]+"' $P/share/Pythia8/xmldoc/*.xml | sort -u
echo
echo "=== OniaProcesses.xml: Onia:all(3S1) doc ==="
grep -A12 'name="Onia:all(3S1)"' $P/share/Pythia8/xmldoc/OniaProcesses.xml | head -20

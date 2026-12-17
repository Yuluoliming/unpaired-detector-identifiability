#!/bin/bash
P=/home/ahrixmarin/hep/pythia8318
echo "=== share tree ==="
find $P/share -maxdepth 3 | head -40
echo "=== any Settings.xml ==="
find / -name "Settings.xml" -path "*Pythia*" 2>/dev/null | head -5
echo "=== onia keys in xmldoc ==="
ls $P/share/Pythia8/xmldoc/ 2>/dev/null | head -20

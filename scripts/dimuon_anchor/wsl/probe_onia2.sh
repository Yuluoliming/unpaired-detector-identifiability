#!/usr/bin/env bash
# Which settings actually switch on quarkonium PRODUCTION (not shower splittings)?
P="$HOME/hep/pythia8"
X="$P/share/Pythia8/xmldoc"
echo "=== xml files mentioning onia / quarkonium ==="
grep -ilE 'onia|quarkonium|charmonium|bottomonium' "$X"/*.xml 2>/dev/null
echo
echo "=== all setting names containing gg2 or qg2 or qqbar2 with ccbar/bbbar ==="
grep -rhoE 'name="[A-Za-z]*[:]?[A-Za-z0-9()\[\]+._-]*(ccbar|bbbar)[A-Za-z0-9()\[\]+._-]*"' "$X" 2>/dev/null | sed 's/name="//; s/"$//' | sort -u | head -40
echo
echo "=== Charmonium / Bottomonium keys ==="
grep -rhoE 'name="(Charmonium|Bottomonium)[^"]*"' "$X" 2>/dev/null | sort -u | head -30
echo
echo "=== Onia keys ==="
grep -rhoE 'name="Onia[^"]*"' "$X" 2>/dev/null | sort -u | head -30
echo DONE

#!/usr/bin/env bash
# Find how Pythia 8.3 spells the dedicated onia-production settings.
P="$HOME/hep/pythia8"
echo "--- Onia: strings in the headers ---"
grep -rhoE 'Onia:[A-Za-z0-9]+' "$P/include" 2>/dev/null | sort -u
echo "--- headers that mention Onia ---"
grep -rlE 'Onia' "$P/include" 2>/dev/null | head
echo "--- private/shared parts of the install ---"
ls "$P" 2>/dev/null
echo "--- any source tree with OniaSettings ---"
find "$HOME" -maxdepth 4 -name 'OniaSettings*' -o -maxdepth 4 -name 'HadronScatter*' 2>/dev/null | head
echo "--- xmldoc listing for onia ---"
ls "$P/share/Pythia8/xmldoc" 2>/dev/null | head -40
echo DONE

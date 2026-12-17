#!/usr/bin/env bash
# Find the correct Pythia 8.3 keys for quarkonium production by reading the
# installed header and XML documentation instead of guessing API calls.
P="$HOME/hep/pythia8"
echo "--- install tree ---"
ls -d "$P" 2>&1
find "$P" -maxdepth 2 -type d 2>/dev/null | head -12
echo "--- Settings.h present? ---"
ls -l "$P/include/Pythia8/Settings.h" 2>&1
echo "--- grep header for bulk-access methods ---"
grep -nE 'public:|  (void|bool|int|string|std::vector<string>|vector<string>)[ ]+[a-zA-Z]+\(' \
     "$P/include/Pythia8/Settings.h" 2>/dev/null | head -40
echo "--- XML documentation files ---"
find "$P" -name '*.xml' 2>/dev/null | head -8
echo "--- quarkonium-related setting names from XML ---"
for pat in Onia Charmonium Bottomonium; do
  echo "  [$pat]"
  grep -rhoE "name=\"[A-Za-z]*(Onia|Charmonium|Bottomonium)[A-Za-z0-9:()\[\]+._-]*\"" \
       "$P/share/Pythia8/xmldoc/" 2>/dev/null | sort -u | head -25
done
echo "--- search the shipped source for 'Onia:' strings ---"
find "$P" -name '*.cc' -o -name '*.h' 2>/dev/null | head -1 >/dev/null
grep -rhoE '"Onia:[A-Za-z0-9]+' "$P/include" 2>/dev/null | sort -u | head -30
echo DONE

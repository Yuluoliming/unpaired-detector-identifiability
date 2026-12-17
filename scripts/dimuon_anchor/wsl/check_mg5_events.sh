#!/usr/bin/env bash
set -o pipefail
RUN="$HOME/hep/mg5_runs/z_smoke"
echo "=== Events tree ==="
find "$RUN/Events" -maxdepth 2 -type f -printf '%10s  %p\n' 2>/dev/null | sort -k2 | head -20
echo
echo "=== did the Pythia 8 step run? (look for hepmc / pythia logs) ==="
find "$RUN" -maxdepth 2 -name '*pythia*' -o -maxdepth 2 -name '*.hepmc*' 2>/dev/null | head
echo
echo "=== run summary / banner ==="
for f in "$RUN/Events/run_01/run_01_tag_1_banner.txt" "$RUN/Events/run_01/"*.txt; do
  [ -f "$f" ] && { echo "--- $f"; head -25 "$f"; break; }
done
echo
echo "=== shower setting actually used ==="
grep -n -i 'shower' "$RUN/Cards/run_card.dat" | head -3
echo DONE

#!/usr/bin/env bash
set -o pipefail
RUN="$HOME/hep/mg5_runs/z_smoke"
LOG="$RUN/run_01_tag_1_debug.log"
echo "=== traceback head ==="
head -40 "$LOG" 2>/dev/null || echo "no log"
echo
echo "=== any '#6' in the cards? ==="
grep -rn '#6' "$RUN/Cards/" 2>/dev/null | head -10
echo
echo "=== pythia8 card contents (first 30 lines) ==="
PC="$RUN/Cards/pythia8_card.dat"
[ -f "$PC" ] && head -30 "$PC" || echo "  no pythia8_card.dat"
echo DONE

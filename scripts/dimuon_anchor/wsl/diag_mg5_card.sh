#!/usr/bin/env bash
set -o pipefail
RUN="$HOME/hep/mg5_runs/z_smoke"
echo "=== where did the shower line land? ==="
grep -n -B3 -A3 'shower' "$RUN/Cards/run_card.dat" | head -20
echo
echo "=== any line starting with #6 or stray text? ==="
grep -n '^ *#6' "$RUN/Cards/run_card.dat" | head
echo
echo "=== tail of the run card ==="
tail -12 "$RUN/Cards/run_card.dat"
echo
echo "=== debug log: the failing line ==="
LOG="$RUN/run_01_tag_1_debug.log"
[ -f "$LOG" ] && tail -30 "$LOG" || echo "  no debug log"
echo DONE

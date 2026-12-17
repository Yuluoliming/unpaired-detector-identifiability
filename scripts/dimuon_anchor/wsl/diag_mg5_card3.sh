#!/usr/bin/env bash
set -o pipefail
LOG="$HOME/hep/mg5_runs/z_smoke/run_01_tag_1_debug.log"
echo "=== deepest frames / the ValueError context ==="
grep -n -B6 -A3 'could not convert string to float' "$LOG" | head -40
echo
echo "=== frames mentioning run_card / read_card / float ==="
grep -nE 'line [0-9]+, in |ValueError|read_card|parse' "$LOG" | tail -25
echo DONE

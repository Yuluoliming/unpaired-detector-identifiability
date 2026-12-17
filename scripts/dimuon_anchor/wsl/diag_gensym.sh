#!/usr/bin/env bash
set -o pipefail
SUB="$HOME/hep/mg5_runs/z_smoke/SubProcesses/P1_qq_ll"
cd "$SUB" || exit 2
echo "=== is gensym present and executable? ==="
ls -l gensym 2>/dev/null || echo "  no gensym"
[ -x ./gensym ] || { echo "  gensym missing -> compile first"; exit 3; }
echo "=== run gensym with an empty stdin, show ALL stdout ==="
printf '' | timeout 60 ./gensym 2>&1 | head -25
echo "=== last line only (what MG5 parses) ==="
printf '' | timeout 60 ./gensym 2>/dev/null | tail -1
echo "=== exit code ==="
printf '' | timeout 60 ./gensym >/dev/null 2>&1; echo "  $?"
echo DONE

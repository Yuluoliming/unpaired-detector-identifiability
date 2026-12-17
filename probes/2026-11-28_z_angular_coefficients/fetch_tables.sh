#!/bin/bash
# Probe: fetch the published tables of the Z angular coefficients at 8 TeV from HEPData (JSON, a few kB each).
#   CMS    arXiv:1504.03512  HEPData ins1359451  Tables 1, 2          (A0 to A4, |y| < 1 and 1 < |y| < 2.1)
#   ATLAS  arXiv:1606.00689  HEPData ins1466778  Tables 22-29, 32-39  (A0 to A7, 0 < |y| < 1, unregularised / regularised)
#                                                Tables 42-49, 52-59  (A0 to A7, 1 < |y| < 2, unregularised / regularised)
# Each record goes into its own folder; nothing in those folders is executed.  sha256 of every file -> tables_sha256.txt
# usage: bash fetch_tables.sh        (run from this folder)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
get() {   # record, table number
  local out="$HERE/hepdata/$1/Table_$2.json"
  [ -s "$out" ] && return 0
  for try in 1 2 3 4 5; do     # the server answers with an HTML page when asked too fast: keep only JSON, wait, ask again
    curl -sS -L -m 90 -A "curl" "https://www.hepdata.net/download/table/$1/Table%20$2/json" -o "$out"
    [ "$(head -c 1 "$out")" = "{" ] && { sleep 3; return 0; }
    rm -f "$out"; sleep 15
  done
  echo "FAILED $1 Table $2"
}
mkdir -p "$HERE/hepdata/ins1359451" "$HERE/hepdata/ins1466778"
for t in 1 2; do get ins1359451 $t; done
for t in $(seq 22 29) $(seq 32 39) $(seq 42 49) $(seq 52 59); do get ins1466778 $t; done
( cd "$HERE/hepdata" && sha256sum ins1359451/*.json ins1466778/*.json > "$HERE/tables_sha256.txt" )
ls -l "$HERE/hepdata/ins1359451" | head -5
echo "files: $(ls "$HERE"/hepdata/*/*.json | wc -l) ; bytes: $(cat "$HERE"/hepdata/*/*.json | wc -c)"

#!/bin/bash
# P1a pilot generation: run the pinned low-mass Delphes card over the pilot
# truth samples and over the fixed-truth replay samples (N replicas each).
#
# Writes: $HOME/delphes_pilot/root/*.root   raw Delphes output (kept on ext4)
#         $HOME/delphes_pilot/logs/*        per-run logs and timing
#         $HOME/delphes_pilot/RUN_MANIFEST.tsv  one row per run
#
# Usage: REPLICAS=64 bash run_delphes_pilot.sh [--quick]
set -u

QUICK=0
if [ "${1:-}" = "--quick" ]; then QUICK=1; fi

P="$HOME/micromamba/envs/hep"
CARD="/mnt/c/Users/AhrixMarin/Desktop/otus_program/configs/otus/cards/delphes/dimuon_lowmass_muononly.tcl"
MISSPEC="/mnt/c/Users/AhrixMarin/Desktop/otus_program/configs/otus/cards/delphes/dimuon_lowmass_misspec.tcl"
IN="/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/hepmc2"
BASE="$HOME/delphes_pilot"
OUT="$BASE/root"
LOG="$BASE/logs"
MANIFEST="$BASE/RUN_MANIFEST.tsv"

if [ "$QUICK" = "1" ]; then
  mkdir -p "$OUT" "$LOG"
else
  rm -rf "$BASE"
  mkdir -p "$OUT" "$LOG"
fi

printf "label\tcard\tcard_sha256\tinput\tinput_sha256\toutput\toutput_sha256\tbytes\twall_s\tmaxrss_kb\texit\n" > "$MANIFEST"

run_one() {  # run_one <label> <card> <input> <output>
  local label="$1" card="$2" input="$3" output="$4"
  local log="$LOG/$label.log" timefile="$LOG/$label.time"
  /usr/bin/time -f "%e %M" -o "$timefile" \
      "$P/bin/DelphesHepMC2" "$card" "$output" "$input" > "$log" 2>&1
  local rc=$?
  local wall maxrss
  if [ -s "$timefile" ]; then
    wall=$(awk '{print $1}' "$timefile")
    maxrss=$(awk '{print $2}' "$timefile")
  else
    wall=""; maxrss=""
  fi
  local csha isha osha bytes
  csha=$(sha256sum "$card" | cut -d' ' -f1)
  isha=$(sha256sum "$input" | cut -d' ' -f1)
  osha=$(sha256sum "$output" 2>/dev/null | cut -d' ' -f1)
  bytes=$(stat -c%s "$output" 2>/dev/null || echo 0)
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
      "$label" "$(basename "$card")" "$csha" "$(basename "$input")" "$isha" \
      "$(basename "$output")" "$osha" "$bytes" "$wall" "$maxrss" "$rc" >> "$MANIFEST"
  echo "  $label rc=$rc wall=${wall}s bytes=$bytes"
  return $rc
}

echo "=== main pilot samples (10k events each, muon-only pilot card) ==="
for region in jpsi z upsilon1s; do
  run_one "main_$region" "$CARD" "$IN/$region.hepmc2" "$OUT/main_$region.root"
done

echo "=== misspecification control (same samples, deliberately wrong resolution) ==="
for region in jpsi z; do
  run_one "misspec_$region" "$MISSPEC" "$IN/$region.hepmc2" "$OUT/misspec_$region.root"
done

if [ "$QUICK" = "1" ]; then
  echo "quick mode: skipping replicas"
else
  REPLICAS="${REPLICAS:-64}"
  echo "=== fixed-truth replay: $REPLICAS replicas per region ==="
  for region in jpsi z upsilon1s; do
    for index in $(seq -w 0 $((REPLICAS - 1))); do
      run_one "replay_${region}_r${index}" "$CARD" "$IN/replay_${region}.hepmc2" \
              "$OUT/replay_${region}_r${index}.root"
    done
    echo "  [$region] $REPLICAS replicas done"
  done
fi

echo "=== manifest ==="
echo "$MANIFEST"
wc -l "$MANIFEST"
echo "=== total output bytes ==="
du -sh "$OUT"

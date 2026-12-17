#!/bin/bash
# Fresh Delphes surrogate paired-calibration sample, seed 20261018 (disjoint from pilot 20261007).
# Uses the pinned pilot cards; outputs ROOT on ext4 to avoid writing large files onto /mnt/c.
set -u
P="$HOME/micromamba/envs/hep"
IN="/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/calibration/hepmc2"
CARD="/mnt/c/Users/AhrixMarin/Desktop/otus_program/configs/otus/cards/delphes/dimuon_lowmass_muononly.tcl"
MISSPEC="/mnt/c/Users/AhrixMarin/Desktop/otus_program/configs/otus/cards/delphes/dimuon_lowmass_misspec.tcl"
BASE="$HOME/delphes_calib_20261018"
OUT="$BASE/root"; LOG="$BASE/logs"
MANIFEST="$BASE/RUN_MANIFEST.tsv"
mkdir -p "$OUT" "$LOG"
printf "label\tcard\tcard_sha256\tinput\tinput_sha256\toutput\toutput_sha256\tbytes\twall_s\tmaxrss_kb\texit\n" > "$MANIFEST"
run_one() {
  local label="$1" card="$2" input="$3" output="$4"
  local log="$LOG/$label.log" timefile="$LOG/$label.time"
  /usr/bin/time -f "%e %M" -o "$timefile" "$P/bin/DelphesHepMC2" "$card" "$output" "$input" > "$log" 2>&1
  local rc=$?
  local wall maxrss
  if [ -s "$timefile" ]; then wall=$(awk '{print $1}' "$timefile"); maxrss=$(awk '{print $2}' "$timefile"); else wall=""; maxrss=""; fi
  local csha isha osha bytes
  csha=$(sha256sum "$card" | cut -d' ' -f1)
  isha=$(sha256sum "$input" | cut -d' ' -f1)
  osha=$(sha256sum "$output" 2>/dev/null | cut -d' ' -f1)
  bytes=$(stat -c%s "$output" 2>/dev/null || echo 0)
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$label" "$(basename "$card")" "$csha" "$(basename "$input")" "$isha" "$(basename "$output")" "$osha" "$bytes" "$wall" "$maxrss" "$rc" >> "$MANIFEST"
  echo "  $label rc=$rc wall=${wall}s bytes=$bytes"
  return $rc
}
echo "=== calibration main samples (2500 events each, muon-only pilot card) ==="
for region in jpsi z upsilon1s; do run_one "main_$region" "$CARD" "$IN/$region.hepmc2" "$OUT/main_$region.root"; done
echo "=== misspecification controls (required by the packaging contract) ==="
for region in jpsi z; do run_one "misspec_$region" "$MISSPEC" "$IN/$region.hepmc2" "$OUT/misspec_$region.root"; done
echo "=== manifest ==="
cat "$MANIFEST"
cp "$MANIFEST" "/mnt/c/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/calibration/RUN_MANIFEST.tsv"
echo "=== done; root dir ==="
du -sh "$OUT"
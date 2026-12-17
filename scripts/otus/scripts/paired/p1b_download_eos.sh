#!/bin/bash
# P1b download over the EOS endpoint (7 MB/s measured, 3x the portal proxy) with
# adler32 verification. Files land in /mnt/d/cms_opendata, never in the repository.
#
# `-k` is required: the CERN chain does not verify from this machine and the
# endpoint redirects to an internal EOS gateway. The checksum is what establishes
# integrity, not TLS.
set -u
EOS=https://eospublic.cern.ch//eos/opendata/cms
OUTROOT=/mnt/d/cms_opendata

get() {  # get <relative-eos-path> <local-name> <subdir> <expected-adler32>
  local rel="$1" name="$2" sub="$3" expected="$4"
  local dir="$OUTROOT/$sub"
  local out="$dir/$name"
  mkdir -p "$dir"
  if [ -s "$out" ] && [ "$(stat -c%s "$out")" -gt 1000000 ]; then
    echo "[resume] $name ($(stat -c%s "$out") bytes)"
  else
    echo "[start ] $name"
  fi
  curl -skL -C - --retry 4 --retry-delay 5 -m 7200 -o "$out" \
    -w "         http=%{http_code} bytes=%{size_download} speed=%{speed_download} B/s time=%{time_total}s\n" \
    "$EOS/$rel"
  local size
  size=$(stat -c%s "$out" 2>/dev/null || echo 0)
  echo "         size=$size"
  local actual
  actual=$(python3 - "$out" <<'PY'
import sys, zlib
value = 1
with open(sys.argv[1], 'rb') as handle:
    for chunk in iter(lambda: handle.read(1 << 22), b''):
        value = zlib.adler32(chunk, value)
print("adler32:%08x" % (value & 0xFFFFFFFF))
PY
)
  if [ "$actual" = "$expected" ]; then
    echo "         checksum OK ($actual)"
  else
    echo "         checksum MISMATCH expected $expected got $actual"
  fi
}

echo "=== 1) record 7744, the online file (Upsilon mass scale, 2.84 GiB) ==="
get "MonteCarlo2012/Summer12_DR53X/DYToMuMu_M-6To15_Tune4C_8TeV-pythia8/AODSIM/PU_S10_START53_V19-v1/00000/00C16D3B-361A-E411-9C87-001E67397A76.root" \
    "00C16D3B-361A-E411-9C87-001E67397A76.root" "7744" "adler32:f023a451"

echo
echo "=== 2) record 12353 reduced NanoAOD (8.61 GiB) ==="
get "derived-data/AOD2NanoAODOutreachTool/DYJetsToLL.root" \
    "DYJetsToLL.root" "12353" "adler32:dfd0d57c"

echo
echo "=== 3) a second 7744 file (on demand; failure is non-fatal) ==="
get "MonteCarlo2012/Summer12_DR53X/DYToMuMu_M-6To15_Tune4C_8TeV-pythia8/AODSIM/PU_S10_START53_V19-v1/00000/00D397DB-C319-E411-A9E3-001E67398142.root" \
    "00D397DB-C319-E411-A9E3-001E67398142.root" "7744" "adler32:35e3cd7b"

echo
echo "=== inventory ==="
ls -l "$OUTROOT"/*/*.root 2>/dev/null
du -sh "$OUTROOT" 2>/dev/null

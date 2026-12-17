#!/usr/bin/env bash
# Generate the Drell-Yan continuum for the Z window with MG5, separately from
# the signal and labelled as such (the neighbour's rule: never mix).
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
CARD=/mnt/c/Users/AhrixMarin/Desktop/otus_rebirth/work/mg5_continuum_z.txt
RUN="$HOME/hep/mg5_runs/z_continuum"
export PYTHIA8DATA="$HOME/hep/pythia8/share/Pythia8/xmldoc"

cd "$MG" || exit 2
timeout 5400 ./bin/mg5_aMC "$CARD" 2>&1 | tail -25

echo "=== patch gfortran flags in the new process dir (the $ descriptor fix) ==="
MO="$RUN/Source/make_opts"
if [ -f "$MO" ] && ! grep -q 'fdec' "$MO"; then
  sed -i -E 's|^(FFLAGS[ \t]*=[ \t]*)|\1-std=legacy -fdec |' "$MO"
  sed -i -E 's|^(FFLAGS[ \t]*\+=?[ \t]*)|\1-std=legacy -fdec |' "$MO"
  sed -i -E 's|(-std=legacy -fdec )+|-std=legacy -fdec |g' "$MO"
  echo "  patched $MO"
  grep -nE '^ *FFLAGS' "$MO" | head -3
fi

echo "=== relaunch after the patch if the LHE is absent ==="
if [ ! -s "$RUN/Events/run_01/unweighted_events.lhe.gz" ]; then
  cat > /tmp/mg5_launch_cont.txt <<EOF
set automatic_html_opening False
set notification_center False
launch $RUN -f
EOF
  timeout 5400 ./bin/mg5_aMC /tmp/mg5_launch_cont.txt 2>&1 | tail -18
fi

echo "=== products ==="
ls -lh "$RUN/Events/run_01/" 2>/dev/null | head
echo DONE

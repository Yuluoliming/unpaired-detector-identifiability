#!/usr/bin/env bash
# The `set` lines after `output` were rejected by MG5's card parser, so the first
# launch used the default run card (10k events, no mass window). Patch the card
# directly -- the format is `value = key ! comment` -- then relaunch.
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
RUN="$HOME/hep/mg5_runs/z_continuum"
RC="$RUN/Cards/run_card.dat"
[ -f "$RC" ] || { echo "missing $RC"; exit 2; }

echo "=== before ==="
grep -nE '^\s*[0-9.eE+-]+\s*=\s*(nevents|ptl|etal|drll|mmll|mmllmax|ebeam1)' "$RC" | head -10

sed -i -E 's/^ *[0-9.eE+-]+ *= *nevents /120000 = nevents /' "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *ptl /0.0 = ptl /'           "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *etal /5.0 = etal /'         "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *drll /0.0 = drll /'         "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *mmll /50.0 = mmll /'        "$RC"
sed -i -E 's/^ *[0-9.eE+-]+ *= *mmllmax /120.0 = mmllmax /' "$RC"

echo "=== after ==="
grep -nE '^\s*[0-9.eE+-]+\s*=\s*(nevents|ptl|etal|drll|mmll|mmllmax)' "$RC" | head -10

echo "=== relaunch ==="
rm -rf "$RUN/run_01" "$RUN/Events/run_01" 2>/dev/null
cat > /tmp/mg5_launch_cont2.txt <<EOF
set automatic_html_opening False
set notification_center False
launch $RUN -f
EOF
cd "$MG" || exit 3
timeout 5400 ./bin/mg5_aMC /tmp/mg5_launch_cont2.txt 2>&1 | tail -16
ls -lh "$RUN/Events/run_01/" 2>/dev/null | head
echo DONE

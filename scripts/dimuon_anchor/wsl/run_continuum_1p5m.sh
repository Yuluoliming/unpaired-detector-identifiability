#!/usr/bin/env bash
# Raise the DY continuum statistics from 120k to 1.5M events.
# Motive: with 107,194 pairs over an 84-bin Z window the template carries ~2.8%
# bin-to-bin noise, while the data has 0.05%. That mismatch alone can explain a
# large chi2/ndf, so more template statistics is the cheapest way to test it.
set -o pipefail
MG="$HOME/hep/mg5amcnlo"
RUN="$HOME/hep/mg5_runs/z_continuum"
RC="$RUN/Cards/run_card.dat"
[ -f "$RC" ] || { echo "missing $RC"; exit 2; }

sed -i -E 's/^ *[0-9]+ *= *nevents /1500000 = nevents /' "$RC"
echo "=== run card ==="
grep -nE 'nevents|mmll' "$RC" | head -4

rm -rf "$RUN/Events/run_01"
printf 'set automatic_html_opening False\nset notification_center False\nlaunch %s -f\n' "$RUN" > /tmp/relaunch_cont.txt
cd "$MG" || exit 3
timeout 7000 ./bin/mg5_aMC /tmp/relaunch_cont.txt 2>&1 | tail -8
echo "=== products ==="
ls -lh "$RUN/Events/run_01/" 2>/dev/null | head
echo DONE

#!/bin/bash
for P in ~/hep/pythia8 ~/hep/pythia8318; do
  echo "=== $P ==="
  grep -rn "allowPhotonRadiation" $P/src $P/include 2>/dev/null | head -20
  echo "--- FSRinDecays in source ---"
  grep -rn "FSRinDecays" $P/src $P/include 2>/dev/null | head -20
done
echo "=== any photon radiation key in Settings ==="
grep -rn "PhotonRadiation" ~/hep/pythia8318/src ~/hep/pythia8318/include 2>/dev/null | head -30

#!/usr/bin/env bash
# Diagnose why the Pythia8 tarball fetch failed.
echo "--- curl status codes ---"
for u in \
  https://pythia.org/download/pythia83/pythia8312.tgz \
  https://pythia.org/download/pythia83/pythia8310.tgz \
  https://pythia.org/download/ \
  https://pythia.org/ ; do
  printf "%-58s " "$u"
  curl -s -o /dev/null -w "%{http_code} %{size_download}\n" -L --max-time 40 "$u"
done
echo "--- index listing (first 40 lines) ---"
curl -s -L --max-time 40 https://pythia.org/download/ 2>/dev/null | head -40
echo "--- any 404 page hint ---"
curl -s -L --max-time 40 https://pythia.org/download/pythia83/pythia8312.tgz 2>/dev/null | head -5

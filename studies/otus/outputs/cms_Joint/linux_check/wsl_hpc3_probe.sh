#!/bin/bash
# Probe: does WSL have the tools, and can it reach HPC3 with the existing key?
set -u
echo "--- tools ---"
for t in ssh scp rsync sftp; do printf '%-6s %s\n' "$t" "$(command -v $t || echo MISSING)"; done
echo "--- ssh version ---"
ssh -V 2>&1
echo "--- key ---"
ls -l "$HOME/.ssh/uci_hpc3"
echo "--- connectivity (BatchMode, 12 s) ---"
timeout 25 ssh -o BatchMode=yes -o ConnectTimeout=12 -i "$HOME/.ssh/uci_hpc3" \
  -o StrictHostKeyChecking=accept-new ziqinl12@hpc3.rcic.uci.edu 'hostname; echo LOGIN_OK' 2>&1 | tail -8
echo "ssh_exit=$?"

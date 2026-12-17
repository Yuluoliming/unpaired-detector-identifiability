#!/bin/bash
uptime
nproc
echo "== top cpu:"
ps -eo pid,pcpu,pmem,etime,comm --sort=-pcpu | head -12
echo "== mem:"; free -g | head -3

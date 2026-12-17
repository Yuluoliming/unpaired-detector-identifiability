echo "=== dmesg oom/kill ==="; dmesg -T 2>/dev/null | grep -iE "oom|killed process|out of memory" | tail -20
echo "=== uptime/load ==="; uptime
echo "=== wsl conf memory ==="; cat /etc/wsl.conf 2>/dev/null; cat /proc/meminfo | head -3
echo "=== lingering procs ==="; pgrep -af "[t]4c_onia_bias_gen" | head; pgrep -c "[t]4c_k4_chain" || true
echo "=== chains_done raw tail ==="; tail -5 /mnt/d/otus_program_data/otus_fastsim/priors/biased_v1/chains_done.txt
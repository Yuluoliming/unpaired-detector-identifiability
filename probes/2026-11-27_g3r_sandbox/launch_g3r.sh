#!/bin/bash
# Sends the five task books of the rerun G3-r of the formal G3 run to the executor, one session after the other (one graphics
# card).  After each session it looks only at two things before the next one is started: the file that the
# next task book requires exists, and the status file records no failed step.  It reads no result.
# The products are checked by the author after the last session (snapshot, verify_g3r.py).
cd "C:/Users/AhrixMarin/Desktop/otus_program" || exit 9
LOG=probes/2026-11-27_g3r_sandbox/formal_run
mkdir -p "$LOG"
OUT=studies/G3-r

gate() {  # $1 file that must exist now
  if [ ! -e "$OUT/$1" ]; then echo "STOP: $OUT/$1 is missing after segment $2"; exit 1; fi
  if grep -q "实际：失败" "$OUT/G3-r_STATUS.md"; then echo "STOP: a step failed in segment $2"; exit 1; fi
  echo "segment $2 done $(date +%H:%M:%S)"
}

echo "start $(date +%H:%M:%S)"
dsh --profile headless '读 C:\Users\AhrixMarin\Desktop\otus_program\task_book\OTUS_PROJECT_G3R_A_INJECTION_TEST_OF_THE_FIT_FOR_DEEPSEEK_2026-11-27.md，照着执行，只输出收尾块。' < /dev/null > "$LOG/dsh_A_stdout.txt" 2> "$LOG/dsh_A_stderr.txt"
gate S4_runs.json A
dsh --profile headless '读 C:\Users\AhrixMarin\Desktop\otus_program\task_book\OTUS_PROJECT_G3R_B1_INJECTION_TEST_OF_THE_FIT_FOR_DEEPSEEK_2026-11-27.md，照着执行，只输出收尾块。' < /dev/null > "$LOG/dsh_B1_stdout.txt" 2> "$LOG/dsh_B1_stderr.txt"
gate parts/pe_K_eps_g0_4_000_050.npz B1
dsh --profile headless '读 C:\Users\AhrixMarin\Desktop\otus_program\task_book\OTUS_PROJECT_G3R_B2_INJECTION_TEST_OF_THE_FIT_FOR_DEEPSEEK_2026-11-27.md，照着执行，只输出收尾块。' < /dev/null > "$LOG/dsh_B2_stdout.txt" 2> "$LOG/dsh_B2_stderr.txt"
gate parts/pe_K_eps_g1_4_000_050.npz B2
dsh --profile headless '读 C:\Users\AhrixMarin\Desktop\otus_program\task_book\OTUS_PROJECT_G3R_B3_INJECTION_TEST_OF_THE_FIT_FOR_DEEPSEEK_2026-11-27.md，照着执行，只输出收尾块。' < /dev/null > "$LOG/dsh_B3_stdout.txt" 2> "$LOG/dsh_B3_stderr.txt"
gate parts/pe_BEY_kappa_033_050.npz B3
dsh --profile headless '读 C:\Users\AhrixMarin\Desktop\otus_program\task_book\OTUS_PROJECT_G3R_C_INJECTION_TEST_OF_THE_FIT_FOR_DEEPSEEK_2026-11-27.md，照着执行，只输出收尾块。' < /dev/null > "$LOG/dsh_C_stdout.txt" 2> "$LOG/dsh_C_stderr.txt"
gate S9_verdict.json C
echo "all five segments done $(date +%H:%M:%S)"

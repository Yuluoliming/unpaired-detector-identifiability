#!/bin/bash
# Sandbox run-through of the driver of the rerun G3-r (payload task_book/G3Fr_payload, deviation D1).
# usage: run_all_r.sh <folder under this directory> <level 1|2|3> [first step] [last step]
# Copies the payload into the folder when it is new, then runs the steps in the order of the task books and
# stops at the first failure.  Sandbox seeds (the driver adds 7,000,000 to every seed); nothing here is a result.
cd "C:/Users/AhrixMarin/Desktop/otus_program" || exit 9
PY=.venv/Scripts/python.exe
SB=probes/2026-11-27_g3r_sandbox/$1
export G3F_SANDBOX=$2
if [ ! -d "$SB" ]; then mkdir -p "$SB" && cp task_book/G3Fr_payload/g3.py task_book/G3Fr_payload/g3core.py "$SB/"; fi
STEPS="S1 POOL REF_ref1 REF_ref2 REF_out1 REF_out2 VM_1 VM_2 VMF ASM CEN PE_K_zero"
for p in a_g0 kappa_g0 c_g0 s_g0 d_g0 eps_g0 a_g1 kappa_g1 c_g1 s_g1 d_g1 eps_g1; do STEPS="$STEPS PE_K_$p"; done
STEPS="$STEPS PE_S_zero PE_S_kappa_g0 PE_S_d_g0 PE_FAR_1 PE_FAR_2 PE_FAR_3 PE_Z_eps PE_BEY_a_1 PE_BEY_a_2 PE_BEY_a_3 PE_BEY_kappa_1 PE_BEY_kappa_2 PE_BEY_kappa_3 FS OOF0 PE_OOF_a PE_OOF_b PE_OOF_c PE_OOF_d OOF2 REP S5"
go=0; [ -z "$3" ] && go=1
for st in $STEPS; do
  [ "$st" = "$3" ] && go=1
  [ $go -eq 0 ] && continue
  s=$(date +%s)
  $PY -B "$SB/g3.py" --step $st > "$SB/last_$st.txt" 2>&1; rc=$?
  echo "== $st rc=$rc $(( $(date +%s) - s )) s"
  if [ $rc -ne 0 ]; then tail -9 "$SB/last_$st.txt" | cut -c1-700; exit 1; fi
  [ "$st" = "$4" ] && break
done
echo "done"

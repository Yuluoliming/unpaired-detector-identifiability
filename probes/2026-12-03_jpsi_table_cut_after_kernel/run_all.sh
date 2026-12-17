for s in ka1 kc; do JTC_STAGE=$s ../../.venv/Scripts/python.exe -B jtc_build.py > log_$s.txt 2>&1; done
JTC_STAGE=main JTC_MODE=real ../../.venv/Scripts/python.exe -B jtc_build.py > log_main.txt 2>&1
JTC_STAGE=ka2kb ../../.venv/Scripts/python.exe -B jtc_build.py > log_ka2kb.txt 2>&1

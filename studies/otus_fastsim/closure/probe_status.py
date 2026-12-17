
import io,os,sys
sys.stdout.reconfigure(encoding="utf-8")
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a_STATUS.md"
print("bytes",os.path.getsize(p))
t=io.open(p,encoding="utf-8").read()
for l in t.split(chr(10)):
    if l.startswith("#") or l[:3] in ("1. ","2. ","3. ","4. ","5. ","6. ","7. ","8. "):
        print(l[:110])
print("--- rows:", sum(1 for l in t.split(chr(10)) if l.startswith("|")))

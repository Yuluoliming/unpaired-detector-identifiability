import hashlib, os, shutil, json, sys

PAY = r"C:\Users\AhrixMarin\Desktop\otus_program\task_book\TMREV1_payload"
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\TMREV1"
OPAY = os.path.join(OUT, "payload")

EXPECT = {
    "SPEC.md": "bae651209d59991287660e06990ca79dcdb9d29af4374d8392567d40bbb5510b",
    "inputs_sha256.json": "ccfc70889ffc69456f3dc4020464feb7059483df045b6d69fe235dcd734fee35",
    "inputs_sha256_SMOKE.json": "a57b3d3a70f89619f8982c8acd430573e0bd8e2c89c58817713def704caa23b7",
}

def sha_lf(path):
    with open(path, "rb") as f:
        b = f.read()
    b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()

os.makedirs(OPAY, exist_ok=True)
bad = []
for name, want in EXPECT.items():
    src = os.path.join(PAY, name)
    dst = os.path.join(OPAY, name)
    if not os.path.exists(dst):
        shutil.copyfile(src, dst)
    got = sha_lf(dst)
    print(name, got, "OK" if got == want else "MISMATCH want " + want)
    if got != want:
        bad.append(name)
print("payload_bad:", bad)
sys.exit(1 if bad else 0)

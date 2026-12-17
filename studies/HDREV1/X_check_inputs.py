"""HDREV1: verify the payload files and the two ROOT inputs (SPEC 1)."""
import os
for _k, _v in (("CUDA_VISIBLE_DEVICES", "-1"), ("OMP_NUM_THREADS", "4"),
               ("NUMEXPR_NUM_THREADS", "4"), ("PYTHONIOENCODING", "utf-8")):
    os.environ[_k] = _v
import hashlib
import json
import time

OUT = os.path.dirname(os.path.abspath(__file__))


def sha_norm(path):
    """sha256 with CRLF normalised to LF (payload files are small)."""
    with open(path, "rb") as f:
        data = f.read()
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def sha_raw(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


res = {"payload": {}, "inputs": {}}
for name, want in (("SPEC.md", "fa45e135ff59d5510f7900db455bfcc71029dddb054f58032eac6decd9ce19eb"),
                   ("inputs_sha256.json", "aae3c53c026ac08dbd15f6bbe08c87efbb2a8decd3a4eea8cc83ab662c0f845a")):
    p = os.path.join(OUT, "payload", name)
    got = sha_norm(p)
    res["payload"][name] = {"sha256_lf": got, "expected": want, "match": got == want}
    print(name, got, "MATCH" if got == want else "MISMATCH")

for tag, p, size, want in (
        ("B", r"D:/cms_opendata/12365/Run2012B_DoubleMuParked.root", 3179316378,
         "5609eadf65920ed39d1c8e2932a29e3353636c35a47023110e3fae31de0b9d93"),
        ("C", r"D:/cms_opendata/12366/Run2012C_DoubleMuParked.root", 4463307037,
         "e4f37a43e142178ca911a11a84f523c468484250a2aa127980b117ccf3f8c9c9")):
    t0 = time.time()
    got = sha_raw(p)
    sz = os.path.getsize(p)
    res["inputs"][tag] = {"path": p, "size": sz, "size_expected": size,
                          "sha256": got, "expected": want,
                          "size_match": sz == size, "match": got == want,
                          "seconds": round(time.time() - t0, 2)}
    print(tag, got, sz, "MATCH" if (got == want and sz == size) else "MISMATCH",
          round(time.time() - t0, 1), "s")

with open(os.path.join(OUT, "X_inputs_check.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, indent=1)

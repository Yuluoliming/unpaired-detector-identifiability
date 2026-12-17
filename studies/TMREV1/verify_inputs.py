import hashlib, os, json, sys

def sha_raw(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def sha_lf(path):
    with open(path, "rb") as f:
        b = f.read()
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()

def main(manifest_path):
    with open(manifest_path) as f:
        m = json.load(f)
    root = m["root"]
    files = m["files"]
    bad = []
    n = 0
    for rel, want in sorted(files.items()):
        p = os.path.join(root, os.path.normpath(rel))
        if not os.path.exists(p):
            print("MISSING", rel)
            bad.append((rel, "missing"))
            continue
        got = sha_raw(p)
        ok = got == want
        if not ok:
            got2 = sha_lf(p)
            ok = got2 == want
            if ok:
                print("NOTE", rel, "matches only with LF normalization")
        n += 1
        if not ok:
            print("MISMATCH", rel, got, "want", want)
            bad.append((rel, got))
        else:
            print("OK", rel)
    print("checked", n, "of", len(files), "bad", len(bad))
    return bad

if __name__ == "__main__":
    bad = main(sys.argv[1])
    sys.exit(1 if bad else 0)

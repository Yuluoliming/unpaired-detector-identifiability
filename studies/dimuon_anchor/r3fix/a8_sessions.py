
import glob, os, re, sys
try:
    import zstandard as zstd
except Exception as e:
    print("no zstandard", e); sys.exit(1)
root = r"C:\Users\AhrixMarin\.dsh\sessions\--C-Users-AhrixMarin-Desktop-otus_rebirth--"
files = glob.glob(os.path.join(root, "*", "session.v4.jsonl.zstd"))
files.sort(key=os.path.getmtime, reverse=True)
print("sessions:", len(files))
dctx = zstd.ZstdDecompressor()
pat = re.compile(rb"19\.6")
for f in files[:30]:
    hits = []
    try:
        with open(f, "rb") as fh:
            rd = dctx.stream_reader(fh)
            buf = b""
            while True:
                chunk = rd.read(1 << 20)
                if not chunk: break
                data = buf + chunk
                for m in pat.finditer(data):
                    seg = data[max(0, m.start()-260): m.end()+260]
                    low = seg.lower()
                    if b"toy" in low or b"total width" in low or b"total_width" in low:
                        hits.append(seg.decode("utf-8", "replace"))
                buf = data[-600:]
                if len(hits) > 4: break
    except Exception as e:
        continue
    if hits:
        print("=== ", os.path.basename(os.path.dirname(f)), os.path.getmtime(f), "hits", len(hits))
        for h in hits[:3]:
            print(re.sub(r"\s+", " ", h)[:420])

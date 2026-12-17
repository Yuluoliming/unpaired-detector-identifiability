
import json, zstandard, re
f = r"C:\Users\AhrixMarin\.dsh\sessions\--C-Users-AhrixMarin-Desktop-otus_rebirth--\session-b2328c8f-e805-4669-a0ed-0781e62f4094\session.v4.jsonl.zstd"
dctx = zstandard.ZstdDecompressor()
with open(f,"rb") as fh:
    rd = dctx.stream_reader(fh)
    buf = b""
    while True:
        ch = rd.read(1<<20)
        if not ch: break
        buf += ch
        while b"\n" in buf:
            line, buf = buf.split(b"\n",1)
            if b"25.55" in line and b"30.55" in line:
                try:
                    d = json.loads(line)
                except Exception:
                    print("unparsed", line[:200]); continue
                print("keys", list(d.keys())[:10])
                print("seq", d.get("seq"), "time", d.get("time") or d.get("ts") or d.get("timestamp"))
                s = json.dumps(d, ensure_ascii=False)
                i = s.find("25.55")
                print(s[max(0,i-600):i+400])

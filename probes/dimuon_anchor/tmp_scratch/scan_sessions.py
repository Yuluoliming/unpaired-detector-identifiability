
import zstandard, io, os, glob, json
base=os.path.expanduser('~/.dsh/sessions')
files=glob.glob(base+'/**/*.jsonl.zstd', recursive=True)
print('files', len(files))
for f in files:
    if 'otus_rebirth' not in f: continue
    try:
        raw=open(f,'rb').read()
        d=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
        txt=d.decode('utf8','replace')
    except Exception as e:
        print('ERR',f,e); continue
    n=txt.count('75.4')
    if n:
        print('====',os.path.basename(os.path.dirname(f)), 'hits',n, 'bytes',len(txt))

import io, sys, re
src, dst, newroot = sys.argv[1], sys.argv[2], sys.argv[3]
s = io.open(src, encoding="utf-8").read()
pat = re.compile(r'^ROOT = r".*"$', re.M)
assert len(pat.findall(s)) == 1
s = pat.sub(lambda m: 'ROOT = r"' + newroot + '"', s)
io.open(dst, "w", encoding="utf-8").write(s)

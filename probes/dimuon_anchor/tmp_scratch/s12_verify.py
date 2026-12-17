import hashlib, json, pathlib, re
meta = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/r3fix/merge_parts_s12.json', encoding='utf-8'))
parts = meta['parts']
n = len(parts)
text = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FULLTEXT_2026-11-04.md').read_text(encoding='utf-8')
lines = text.split(chr(10))
start = None
for i, l in enumerate(lines):
    if l.strip() == '| 部分 | 源文件 | 字节 | 行数 | sha256 |':
        start = i + 2
        break
assert start is not None, 'appendix header not found'
rows = []
i = start
while i < len(lines) and lines[i].startswith('|'):
    cells = [c.strip() for c in lines[i].split('|')[1:-1]]
    if len(cells) == 5:
        rows.append(cells)
    i += 1
assert len(rows) == n, ('appendix row count', len(rows), n)
checks = []
for idx, (row, (path, label)) in enumerate(zip(rows, parts), 1):
    b = pathlib.Path(path).read_bytes()
    t = b.decode('utf-8')
    nlines = t.count(chr(10)) + (0 if t.endswith(chr(10)) else 1)
    sha = hashlib.sha256(b).hexdigest()
    ok = (row[0] == str(idx) and row[1] == path and row[2] == str(len(b)) and row[3] == str(nlines) and row[4] == sha)
    checks.append({'index': idx, 'path': path, 'bytes_ok': row[2] == str(len(b)), 'lines_ok': row[3] == str(nlines), 'sha_ok': row[4] == sha, 'row_ok': ok, 'expected_sha256': sha, 'row_sha256': row[4]})
bodies = []
for path, label in parts:
    body = pathlib.Path(path).read_bytes().decode('utf-8').rstrip(chr(10)).replace(chr(13)+chr(10), chr(10)).rstrip(chr(13))
    bodies.append({'path': path, 'present': body in text})
all_present = all(b['present'] for b in bodies)
total_line = [l for l in lines if l.startswith('合计：')]
total_ok = len(total_line) == 1 and total_line[0].startswith('合计：' + str(n) + ' 份源文件共')
result = {'n_parts': n, 'appendix_rows': len(rows), 'all_rows_ok': all(c['row_ok'] for c in checks), 'all_sha_ok': all(c['sha_ok'] for c in checks), 'all_bytes_ok': all(c['bytes_ok'] for c in checks), 'all_lines_ok': all(c['lines_ok'] for c in checks), 'all_present': all_present, 'total_line_ok': total_ok, 'total_line': total_line[0] if len(total_line)==1 else None, 'merged_bytes': len(text.encode('utf-8')), 'merged_lines': text.count(chr(10)), 'checks': checks, 'presence': bodies}
pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s12_verify.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
print('parts=%d rows=%d all_rows_ok=%s all_sha_ok=%s all_present=%s total_ok=%s merged_bytes=%d merged_lines=%d' % (n, len(rows), result['all_rows_ok'], result['all_sha_ok'], all_present, total_ok, result['merged_bytes'], result['merged_lines']))
bad = [c['path'] for c in checks if not c['row_ok']]
print('bad_rows=' + repr(bad))
import json, pathlib, shutil, sys
ops = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s12_edits.json', encoding='utf-8'))
def apply(path, actions):
    raw = pathlib.Path(path).read_bytes().decode('utf-8')
    crlf = '\r\n' in raw
    s = raw.replace('\r\n', '\n')
    for a in actions:
        op = a['op']
        if op == 'replace':
            old = a['old'].replace('\r\n','\n'); new = a['new'].replace('\r\n','\n')
            c = s.count(old)
            assert c == 1, (path, 'replace count', c, old[:70])
            s = s.replace(old, new)
        elif op == 'insert_after_prefix':
            lines = s.split('\n')
            idx = [i for i,l in enumerate(lines) if l.startswith(a['prefix'])]
            assert len(idx) == 1, (path, 'prefix count', len(idx), a['prefix'])
            lines.insert(idx[0]+1, a['line'])
            s = '\n'.join(lines)
        elif op == 'append':
            s = s.rstrip('\n') + a['text'].replace('\r\n','\n') + '\n'
        else:
            raise SystemExit('bad op '+op)
    if crlf:
        s = s.replace('\n','\r\n')
    pathlib.Path(path).write_bytes(s.encode('utf-8'))
    print(path, 'ok', len(s.encode('utf-8')), 'bytes', s.count('\n'), 'lines')
for path, key in [('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_REPORT_2026-11-04.md','report'),('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md','cv'),('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md','status')]:
    bak = path + '.bak_s12'
    shutil.copy2(path, bak)
    apply(path, ops[key])
    print('  backup', bak)
import pathlib
p = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/r3fix/merge_s12.py')
s = p.read_text(encoding='utf-8')
old = "checks = [{'path': it['path'], 'present': body.replace(chr(13)+chr(10), chr(10)) in merged} for it, body in zip(info, bodies)]"
new = "checks = [{'path': it['path'], 'present': body.replace(chr(13)+chr(10), chr(10)).rstrip(chr(13)) in merged} for it, body in zip(info, bodies)]"
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s, encoding='utf-8', newline='\n')
print('patched')
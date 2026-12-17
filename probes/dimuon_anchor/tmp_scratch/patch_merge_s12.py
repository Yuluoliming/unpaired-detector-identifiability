import pathlib
p = pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/r3fix/merge_s12.py')
s = p.read_text(encoding='utf-8')
old = "print(json.dumps(result, ensure_ascii=False, indent=1))"
new = "pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s12_merge_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')\nprint('merged_parts=%d all_present=%s merged_bytes=%d merged_lines=%d' % (n, result['all_present'], result['merged_bytes'], result['merged_lines']))"
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s, encoding='utf-8', newline='\n')
print('patched')
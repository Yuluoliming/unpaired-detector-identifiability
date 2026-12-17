import hashlib, json, os, pathlib, re, shutil
meta = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/r3fix/merge_parts_s12.json', encoding='utf-8'))
parts = meta['parts']
n = len(parts)
info = []
bodies = []
for path, label in parts:
    b = pathlib.Path(path).read_bytes()
    t = b.decode('utf-8')
    info.append({'path': path, 'label': label, 'bytes': len(b), 'chars': len(t), 'lines': t.count(chr(10)) + (0 if t.endswith(chr(10)) else 1), 'sha256': hashlib.sha256(b).hexdigest()})
    bodies.append(t.rstrip(chr(10)))
out = []
out.append(meta['title'])
out.append('')
out.extend(meta['preface'])
out.append('')
out.append('## 目录')
out.append('')
for i, it in enumerate(info, 1):
    out.append(str(i) + '. 第 ' + str(i) + ' 部分 ｜ ' + it['label'] + ' ｜ ' + it['path'] + ' ｜ ' + str(it['bytes']) + ' 字节 / ' + str(it['lines']) + ' 行')
out.append('')
out.append('（正文中每个部分的标题沿用原文件的一级标题；各报告内部的相对路径均相对 docs/ 解析。）')
for i, (it, body) in enumerate(zip(info, bodies), 1):
    out.append('')
    out.append('---')
    out.append('')
    out.append('## 第 ' + str(i) + ' 部分 ｜ ' + it['label'])
    out.append('')
    out.append('来源：' + it['path'] + '　｜　' + str(it['bytes']) + ' 字节　｜　' + str(it['lines']) + ' 行　｜　sha256 ' + it['sha256'][:16] + '…')
    out.append('以下为该文件原文逐字复制，未做任何改写或删除。')
    out.append('')
    out.append(body)
out.append('')
out.append('---')
out.append('')
out.append('## ' + meta['footer_title'])
out.append('')
out.append('每部分与其源文件的完整 sha256 对照如下；任一行的 sha256 与源文件不符，即说明合并过程改动了该文件。')
out.append('')
out.append('| 部分 | 源文件 | 字节 | 行数 | sha256 |')
out.append('| --- | --- | --- | --- | --- |')
for i, it in enumerate(info, 1):
    out.append('| ' + str(i) + ' | ' + it['path'] + ' | ' + str(it['bytes']) + ' | ' + str(it['lines']) + ' | ' + it['sha256'] + ' |')
out.append('')
total_chars = sum(it['chars'] for it in info)
out.append('合计：' + str(n) + ' 份源文件共 ' + str(sum(it['bytes'] for it in info)) + ' 字节、' + str(sum(it['lines'] for it in info)) + ' 行、' + str(total_chars) + ' 字符。')
out.append('')
out.append('重建方法：把每个部分的正文原样保存为 docs/ 下同名文件（去掉合并时加的分隔线与来源行），即可用上表 sha256 校验；本合集不含任何只存在于合集、不存在于源文件的段落。')
text = chr(10).join(out) + chr(10)
target = 'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FULLTEXT_2026-11-04.md'
bak = target + '.bak_s12'
if not os.path.exists(bak):
    shutil.copy2(target, bak)
pathlib.Path(target).write_bytes(text.encode('utf-8'))
merged = pathlib.Path(target).read_text(encoding='utf-8')
checks = [{'path': it['path'], 'present': body.replace(chr(13)+chr(10), chr(10)).rstrip(chr(13)) in merged} for it, body in zip(info, bodies)]
result = {'merged_bytes': len(merged.encode('utf-8')), 'merged_chars': len(merged), 'merged_lines': merged.count(chr(10)), 'n_parts': n, 'total_src_bytes': sum(it['bytes'] for it in info), 'total_src_chars': total_chars, 'all_present': all(c['present'] for c in checks), 'checks': checks, 'info': info, 'backup': bak}
pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s12_merge_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
print('merged_parts=%d all_present=%s merged_bytes=%d merged_lines=%d' % (n, result['all_present'], result['merged_bytes'], result['merged_lines']))

import io, os, re
p = os.path.join('docs','T8a-r3_REPORT.md')
t = io.open(p, encoding='utf-8').read()
s46 = io.open(os.path.join('work','closure','sec46.md'), encoding='utf-8').read().strip()
s47 = io.open(os.path.join('work','closure','sec47.md'), encoding='utf-8').read().strip()
h46 = '### 4.6 结果：onia 逐步表'
h47 = '### 4.7 结果：Z 逐步表与 s 扫描'
def repl_after(t, head, body):
    i = t.index(head) + len(head)
    j = t.index('\n### ', i) if '\n### ' in t[i:] else t.index('\n## ', i)
    seg = t[i:j]
    assert '（待填。）' in seg, seg[:80]
    body_wo_head = body.split('\n',1)[1]
    return t[:i] + '\n' + body_wo_head.strip() + '\n' + t[j:], j
t2, _ = repl_after(t, h46, s46)
t2, _ = repl_after(t2, h47, s47)
old = 'onia 三者在本轮写作时为 @@{"status": "pending_y4"}@@，待 Y4 onia 阶梯落盘后补（汇总在 4.6）。'
old = old.replace('@@','')
new = ('onia 三者取 4.6 的 S5（名义 E）：J/ψ rel_mu −0.0037%、rel_sigma −0.1021%；'
       'ψ(2S) −0.0021% / −0.1128%；Υ(1S) +0.0006% / +0.1973%（配对 bootstrap 增量标准差见 4.6）。')
if old in t2:
    t2 = t2.replace(old, new)
    print('patched y4_closure line')
else:
    print('WARN: y4_closure line not found')
io.open(p,'w',encoding='utf-8').write(t2)
print('len', len(t2))

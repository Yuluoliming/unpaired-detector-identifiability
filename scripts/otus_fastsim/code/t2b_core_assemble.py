# -*- coding: utf-8 -*-
import re
shards = ['A','B','C','D']
parts=[]
heads=[]
for s in shards:
    p='lit/ann_t2b_shard%s.md' % s
    t=open(p,encoding='utf-8').read().strip()
    lines=t.splitlines()
    if lines[0].startswith('# '):
        lines = lines[1:]
    body='\n'.join(lines).strip()
    heads += re.findall(r'^### .*$', body, re.M)
    parts.append(body)

intro = """# T2b B4 精读标注（15 篇）

本文件只收 T2b B4 指定的 15 篇精读：K1、K2、K3、P002、P018、P040、P061、P173、P116、P418、P419、P409、P410、2401.02692、P332。编号 P### 沿用 T2 目录（lit/catalog.csv、lit/catalog_t2b.csv），K1–K8 为 T2b 任务书线索编号。每篇 11 个字段，字段定义见 lit/B4_ANN_SPEC.md：T2 的七字段（问题／方法／训练数据／对象与运动学范围／验证方式与主要结果／局限／与我们的关系）加“与 fastsim 修正层的关系”“是否必须作为基线”“关键数字与事实”“原话摘录”。

页码指 lit/raw/t2b/text/ 下由 PyMuPDF 抽取的全文文本中的 === PAGE n === 分页；只有摘要可得的篇目（P419）不标页码，相关字段注明“仅摘要”。文中未出现的量写“文中未给出”，推断标 [推断]。

来源：由分片文件 lit/ann_t2b_shard{A,B,C,D}.md 合并，未改动各篇内容；元数据以 lit/seeds_t2b.csv 与 lit/catalog_t2b.csv 为准。

P018 标注更正：T2 目录曾把 P018 标为“无配对”。B4 核对全文后确认，其训练使用同一全模拟事件内 generator-level 对象与 reco-level 目标按 generator matching 配对，未使用真实数据；旧文件 lit/catalog.csv 按 R6 不修改，本文件与 T2b 报告以此为准。
"""
out = intro + '\n' + '\n\n'.join(parts) + '\n'
open('C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/core_annotated_t2b.md','w',encoding='utf-8',newline='\n').write(out)
print('bytes', len(out.encode()))
print('sections', len(heads))
for h in heads:
    print(h)

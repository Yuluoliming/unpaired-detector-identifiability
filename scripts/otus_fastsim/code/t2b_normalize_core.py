# -*- coding: utf-8 -*-
import re
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/core_annotated_t2b.md'
t=open(p,encoding='utf-8').read()
fields=['问题','方法','训练数据','对象与运动学范围','验证方式与主要结果','局限','与我们的关系','与 fastsim 修正层的关系','是否必须作为基线','关键数字与事实','原话摘录']
n=0
for f in fields:
    pat=re.compile(r'^\*\*'+re.escape(f)+r'\*\*[:：]\s*',re.M)
    t,k=pat.subn('- '+f+'：',t)
    n+=k
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('normalized',n)
# verify
secs=re.split(r'^### ',t,flags=re.M)[1:]
print('sections',len(secs))
bad=0
for s in secs:
    miss=[f for f in fields if not re.search(r'^- '+re.escape(f)+r'[:：]',s,flags=re.M)]
    if miss:
        bad+=1
        print('MISS',s.splitlines()[0][:60],miss)
print('bad',bad)

# -*- coding: utf-8 -*-
import re
t=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/core_annotated_t2b.md',encoding='utf-8').read()
secs=re.split(r'^### ',t,flags=re.M)[1:]
fields=['问题','方法','训练数据','对象与运动学范围','验证方式与主要结果','局限','与我们的关系','与 fastsim 修正层的关系','是否必须作为基线','关键数字与事实','原话摘录']
for s in secs:
    title=s.splitlines()[0][:50]
    body=s
    miss=[f for f in fields if not re.search(r'^[-*] ?(\*\*)?'+re.escape(f)+r'(\*\*)?[:：]',body,flags=re.M)]
    print(len(miss), title, 'MISS:'+','.join(miss))

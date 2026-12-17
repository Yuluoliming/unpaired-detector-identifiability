import re, json
s=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
c=re.sub(r'\s+',' ',s)
anchors=[
 r'the amplitudes $a_0$ and $b$ are constrained to $0.17\%$',
 r'are $0.17\%$, $1.66\%$, $40\%$ and $393\%$ of $\theta_0$ for',
 r'gives $\mathrm{cond}(J_nC^{-1/2})=4.7\times10^{3}$',
 r'so $\sigma_\phi$ is about 2300',
 r'mean $\log^2 r$ $0.0080$ against $0.0074$',
]
for a in anchors:
    print(c.count(a), repr(a[:70]))

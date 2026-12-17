
import yaml
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
d=yaml.safe_load(open(p,encoding='utf-8'))
fixes={
 'Abstract':'fix only $a_0^2+2',
 'What the resonance anchors determine':'widths fix only $a_0^2+2',
 'Discussion':'combination $a_0^2+2',
}
for sec,newa in fixes.items():
    hits=[o for o in d['occurrences'] if o['quantity']=='two_sigma_c_term' and o['text']=='2' and o['section']==sec and o['anchor']=='+2\\sigma_c']
    if len(hits)!=1: raise SystemExit('hits '+str(len(hits))+' '+sec)
    hits[0]['anchor']=newa; hits[0]['nth']=2
    print('patched',sec,newa)
yaml.safe_dump(d,open(p,'w',encoding='utf-8'),sort_keys=False,width=100000,allow_unicode=True)

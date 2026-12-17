
import yaml
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
d=yaml.safe_load(open(p,encoding='utf-8'))
paper=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()

def repl(prefix, text, nth, new_anchor, new_nth, section):
    hits=[o for o in d['occurrences'] if o['anchor'].startswith(prefix) and o['text']==text and o['nth']==nth and o['section']==section]
    if len(hits)!=1:
        raise SystemExit('hits %d for %r %s %d' % (len(hits),prefix,text,nth))
    o=hits[0]
    o['anchor']=new_anchor
    o['nth']=new_nth
    print('patched',o['quantity'],repr(new_anchor),new_nth)

repl('$a_0^2+2\\sigma_c^2$, where', '2',1,'+2\\sigma_c',1,'Abstract')
repl('$\\sigma_c^2$ to', '2',1,'/2$, so the',1,'What the resonance anchors determine')
repl('widths fix only $a_0^2+2', '2',1,'+2\\sigma_c',1,'What the resonance anchors determine')
repl('many. The best four are the cells', '5',1,'}<5$~GeV',1,'What the resonance anchors determine')
repl('many. The best four are the cells', '0',1,'with $0<\\overline{|\\eta|}',1,'What the resonance anchors determine')
repl('many. The best four are the cells', '0',2,'; $0<\\overline{|\\eta|}',1,'What the resonance anchors determine')
repl('many. The best four are the cells', '8',1,'$8<\\overline{p_T}<15',1,'What the resonance anchors determine')
repl('spectra the resolution slope', '2',1,'+2\\sigma_c',1,'Discussion')
yaml.safe_dump(d,open(p,'w',encoding='utf-8'),sort_keys=False,width=100000,allow_unicode=True)
print('written')

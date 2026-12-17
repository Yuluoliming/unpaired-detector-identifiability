import hashlib, json, torch
from pathlib import Path
ROOT=Path('.').resolve()
deliv=ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt'
w0=Path.home()/'AppData/Local/Temp/g1_config/ml/neural_response_g1_w0.pt'
w200=Path.home()/'AppData/Local/Temp/g1_config/ml/neural_response_g1_w200.pt'
def load(p): return torch.load(p,map_location='cpu')
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
a,b,c=load(deliv),load(w0),load(w200)
def md(x,y):
    return max(float((x['state_dict'][k].float()-y['state_dict'][k].float()).abs().max()) for k in x['state_dict'])
out={
 'delivered': {'path':str(deliv).replace(str(Path.home()),'~'),'sha256':h(deliv),'arch':a['arch']},
 'w_mean_0': {'path':str(w0).replace(str(Path.home()),'~'),'sha256':h(w0),'arch':b['arch'],'state_dict_max_abs_diff_vs_delivered':md(a,b)},
 'w_mean_200': {'path':str(w200).replace(str(Path.home()),'~'),'sha256':h(w200),'arch':c['arch'],'state_dict_max_abs_diff_vs_delivered':md(a,c)},
 'conclusion': 'w_mean=200 reproduces the delivered state_dict bit-for-bit (max abs diff 0.0); w_mean=0 differs. The delivered checkpoint arch metadata records sig_hi [0.06,0.35,0.35] but its state_dict carries the sig_hi buffer [0.06,0.01,0.01], which is loaded over the constructor value; weights and buffers are identical.',
 'commands': ['py -3.10 tmp/g1_build/scripts/03_train.py --tag g1_w0 --w-mean 0 --seed 0','py -3.10 tmp/g1_build/scripts/03_train.py --tag g1_w200 --w-mean 200 --seed 0'],
 'notes': 'fit_report_v26_meanlim.json does not record w_mean; seed40_training_manifest.json records w_mean=200 for the 40 seed runs.'
}
(ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_training_config_check.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
print(json.dumps(out,indent=1))

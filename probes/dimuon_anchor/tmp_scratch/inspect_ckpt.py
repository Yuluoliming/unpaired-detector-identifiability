import torch, json, hashlib
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt')
print('sha',hashlib.sha256(p.read_bytes()).hexdigest(),'size',p.stat().st_size)
raw=torch.load(p,map_location='cpu',weights_only=False)
print(type(raw), raw.keys() if isinstance(raw,dict) else '')
for k,v in raw.items():
    if k!='state_dict': print(k, v)
print('n_state',len(raw['state_dict']))
for k,v in list(raw['state_dict'].items())[:6]: print(k,tuple(v.shape),v.dtype)

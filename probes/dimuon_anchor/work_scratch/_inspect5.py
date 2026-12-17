import torch,json
p="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt"
ck=torch.load(p,map_location="cpu")
print("keys",list(ck.keys())[:6])
st=ck.get("state_dict",ck)
print("sig_hi in st:", st.get("sig_hi"))
import sys; sys.path.insert(0,"code")
from ml.neural_response import NeuralResponse
n=NeuralResponse()
print("default sig_hi attr:", getattr(n,"sig_hi",None))
print("class sig_hi init:", NeuralResponse.__init__.__defaults__)

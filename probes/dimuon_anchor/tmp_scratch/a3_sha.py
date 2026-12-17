import hashlib
for f in ('neural_response_v26_meanlim.pt','neural_response_v26_history.pt'):
 print(f,hashlib.sha256(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'+f,'rb').read()).hexdigest())

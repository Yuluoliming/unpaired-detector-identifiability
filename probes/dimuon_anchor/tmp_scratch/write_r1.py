import json,os,shutil
os.makedirs('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r1_walltime',exist_ok=True)
for f in ['fit_report_v26_walltime_r1.json','fit_history_v26_walltime_r1.json','neural_response_v26_walltime_r1.pt']:
 shutil.move('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'+f,'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r1_walltime/'+f)
rep=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r1_walltime/fit_report_v26_walltime_r1.json',encoding='utf-8'))
out={
 'wall_s':rep['wall_s'],
 'wall_s_rounded_10':80,
 'gpu':'NVIDIA GeForce RTX 4080 Laptop GPU',
 'steps':rep['steps'],
 'n_pairs':rep['n_pairs'],
 'regions':rep['regions'],
 'bins_used':rep['bins_used'],
 'final_loss':rep['final_loss'],
 'seed':0,
 'config':{'sig_hi_a':0.06,'sig_hi_bc':0.01,'ftail':0.06,'components':3},
 'command':'py -3.10 code/ml/fit_anchors_v2.py --regions jpsi --components 3 --steps 700 --n-pairs 200000 --sig-hi-a 0.06 --sig-hi-bc 0.01 --ftail 0.06 --tag v26_walltime_r1',
 'outputs':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/r1_walltime/',
 'delivered_archive_wall_s':134.9,
 'note':'new run on the local RTX 4080 Laptop; delivered fit_report_v26_meanlim.json records 134.9 s from an earlier run'
}
json.dump(out,open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/training_walltime.json','w',encoding='utf-8'),indent=1)
print(json.dumps(out,indent=1))

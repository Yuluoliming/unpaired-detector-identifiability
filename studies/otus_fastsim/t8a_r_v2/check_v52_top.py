import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_2_gen_donor.json'))
print('top', {k:d[k] for k in ('n_entries','sum_w','n_entries_in_fit','sum_w_in_fit','wall_s','wall_generation_s')})
print('conclusion', d['conclusion']['donor_resolution_excluded'], d['conclusion']['difference_rel_sigma_pp'])
print('generation wall', d['generation']['wall_s'])
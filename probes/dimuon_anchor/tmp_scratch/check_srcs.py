import yaml,json
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for q in ['roundtrip_max_rel_err','z_free_voigt_gauss_807','z_fitted_sigma','z_voigt_0','z_voigt_1','z_voigt_2']:
    print(q,json.dumps(m['quantities'][q],ensure_ascii=False)[:400])

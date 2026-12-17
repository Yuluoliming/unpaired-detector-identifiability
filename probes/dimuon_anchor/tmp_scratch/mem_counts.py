import yaml
m=yaml.safe_load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml",encoding="utf-8"))
print("quantities",len(m["quantities"]),"occurrences",len(m["occurrences"]))
print("retired",sum(1 for q in m["quantities"].values() if q.get("retired")))

import json
d = json.load(open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U0_setup.json'))
def short(x, depth=0):
    if isinstance(x, dict):
        return {k: short(v, depth+1) for k, v in x.items()}
    if isinstance(x, list) and len(x) > 6:
        return x[:4] + ['...']
    return x
print(json.dumps(short(d), indent=1)[:3500])

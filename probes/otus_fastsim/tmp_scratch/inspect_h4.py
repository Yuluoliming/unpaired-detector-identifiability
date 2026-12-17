import json
d = json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H4_b0_val_metrics.json'))
def show(name, obj, depth=0):
    pad = ' ' * depth
    if isinstance(obj, dict):
        print(pad + name + ' {' + ', '.join(list(obj.keys())[:16]) + ('...' if len(obj) > 16 else '') + '}')
        if depth < 3:
            for k in list(obj.keys())[:8]:
                show(k, obj[k], depth + 2)
    elif isinstance(obj, list):
        print(pad + name + ' [list %d]' % len(obj))
        if obj and depth < 3:
            show(' [0]', obj[0], depth + 2)
    else:
        print(pad + name + ' = ' + repr(obj)[:110])
for k in ['d4', 'zero_reference', 'pairs', 'sample_stats', 'cell_table', 'runtime_seconds']:
    show(k, d[k])

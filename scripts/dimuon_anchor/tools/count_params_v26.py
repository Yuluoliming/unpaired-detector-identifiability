"""Count trainable parameters and buffers in the delivered checkpoint without importing torch.

Writes results/ml/param_count_v26.json. Buffers (mu_max, sig_lo, sig_hi, scale_ladder,
sig_init, f_tail_max) are fixed bounds, not trained, and are counted separately.
"""
import collections, hashlib, json, math, pickle, zipfile
from pathlib import Path
CK = Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt')
BUFFERS = {'mu_max', 'sig_lo', 'sig_hi', 'scale_ladder', 'sig_init', 'f_tail_max'}
def rebuild(storage, offset, size, stride, *a):
    return ('T', tuple(size))
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name == '_rebuild_tensor_v2':
            return rebuild
        if name == '_rebuild_parameter':
            return lambda d, rg, bh, *a: d
        if mod == 'collections' and name == 'OrderedDict':
            return collections.OrderedDict
        try:
            return super().find_class(mod, name)
        except Exception:
            return lambda *a, **k: ('X', mod, name)
    def persistent_load(self, pid):
        return pid
z = zipfile.ZipFile(CK)
pk = [n for n in z.namelist() if n.endswith('data.pkl')][0]
sd = U(z.open(pk)).load()['state_dict']
rows = {k: (list(v[1]), math.prod(v[1]) if v[1] else 1) for k, v in sd.items()}
train = sum(n for k, (s, n) in rows.items() if k not in BUFFERS)
buf = sum(n for k, (s, n) in rows.items() if k in BUFFERS)
out = {'checkpoint': str(CK).replace('\\', '/'), 'sha256': hashlib.sha256(CK.read_bytes()).hexdigest(),
       'n_trainable': train, 'n_buffer_entries': buf, 'n_state_dict_entries': train + buf,
       'buffers': sorted(BUFFERS), 'tensors': {k: s for k, (s, n) in rows.items()}}
Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/param_count_v26.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print(train, buf, train + buf)

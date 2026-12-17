"""Re-anchor stale number-map occurrences after the round-4 writing edit (Claude, 2026-11-05).

Pairs each STALE_ANCHOR occurrence with an UNMAPPED paper token of the same text by
local-context similarity, writes fresh unique anchors, and leaves the rest for review.
Usage: python3 tmp/claude_reanchor_20261105.py [--write] [--min 0.45]
Without --write it only writes tmp/reanchor_review.json.
"""
import argparse
import copy
import difflib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path('.').resolve()
sys.path.insert(0, str(ROOT / 'code' / 'tools'))
import check_paper_numbers as cpn  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--write', action='store_true')
ap.add_argument('--min', type=float, default=0.45)
args = ap.parse_args()

MAP = ROOT / 'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
chk = cpn.Checker(MAP)
res = chk.run()
spec = yaml.safe_load(MAP.read_text(encoding='utf-8'))
occs = spec['occurrences']
assert len(occs) == len(res['results'])

C = chk.collapsed
raw2c = {}
for ci, ri in enumerate(chk.idx):
    raw2c.setdefault(ri, ci)


def cpos(raw):
    while raw not in raw2c:
        raw += 1
    return raw2c[raw]


def old_local(o, w=45):
    a = cpn.collapse(o.get('anchor', ''))
    t = o['text']
    pos, start = -1, 0
    for _ in range(int(o.get('nth', 1))):
        pos = a.find(t, start)
        if pos < 0:
            break
        start = pos + 1
    if pos < 0:
        return a, a
    return a[max(0, pos - w):pos], a[pos + len(t):pos + len(t) + w]


def new_local(p, t, w=45):
    return C[max(0, p - w):p], C[p + len(t):p + len(t) + w]


def make_anchor(p, t):
    for w in (40, 60, 80, 110, 150, 200):
        a0, b0 = max(0, p - w), min(len(C), p + len(t) + w)
        anc = C[a0:b0].strip()
        lead = len(C[a0:b0]) - len(C[a0:b0].lstrip())
        rel = p - a0 - lead
        if C.count(anc) != 1:
            continue
        nth, start = 0, 0
        while True:
            q = anc.find(t, start)
            if q < 0 or q > rel:
                break
            nth += 1
            start = q + 1
        if anc.find(t, 0) < 0:
            continue
        # verify nth lands on rel
        q, start = -1, 0
        for _ in range(nth):
            q = anc.find(t, start)
            start = q + 1
        if q == rel:
            return anc, nth
    raise RuntimeError('no unique anchor for %r at %d' % (t, p))


stale = [i for i, r in enumerate(res['results']) if r['status'] == 'STALE_ANCHOR']
unm = res['unmapped']
upos = {u['occ_id']: cpos(int(chk.occ_pos[u['occ_id']])) for u in unm}

pairs = []
for i in stale:
    o = occs[i]
    ol, orr = old_local(o)
    for u in unm:
        if u['text'] != o['text']:
            continue
        nl, nr = new_local(upos[u['occ_id']], u['text'])
        sl = difflib.SequenceMatcher(None, ol[::-1], nl[::-1]).ratio()
        sr = difflib.SequenceMatcher(None, orr, nr).ratio()
        sc = 0.5 * (sl + sr) + (0.05 if u['section'] == o.get('section') else 0.0)
        pairs.append((sc, i, u['occ_id']))
pairs.sort(reverse=True)

used_o, used_u, assign = set(), set(), {}
for sc, i, uid in pairs:
    if sc < args.min or i in used_o or uid in used_u:
        continue
    used_o.add(i)
    used_u.add(uid)
    assign[i] = (uid, sc)

new_occs = []
review = {'assigned': [], 'dropped_stale': [], 'unmapped_left': []}
umap = {u['occ_id']: u for u in unm}
for i, o in enumerate(occs):
    if i in assign:
        uid, sc = assign[i]
        u = umap[uid]
        anc, nth = make_anchor(upos[uid], u['text'])
        n = copy.deepcopy(o)
        n['anchor'] = anc
        n['nth'] = nth
        n['section'] = u['section']
        new_occs.append(n)
        review['assigned'].append({'quantity': o['quantity'], 'text': o['text'], 'score': round(sc, 3),
                                   'line': u['line'], 'old': ' '.join(old_local(o, 30)), 'new': ' '.join(new_local(upos[uid], u['text'], 30))})
    elif i in stale:
        review['dropped_stale'].append({'quantity': o['quantity'], 'text': o['text'], 'section': o.get('section'),
                                        'old': ' '.join(old_local(o, 40))})
    else:
        new_occs.append(o)
for u in unm:
    if u['occ_id'] not in used_u:
        p = upos[u['occ_id']]
        review['unmapped_left'].append({'occ_id': u['occ_id'], 'line': u['line'], 'section': u['section'],
                                        'text': u['text'], 'ctx': C[max(0, p - 70):p] + '[[' + u['text'] + ']]' + C[p + len(u['text']):p + len(u['text']) + 50]})

review['counts'] = {k: len(v) for k, v in review.items() if isinstance(v, list)}
Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/reanchor_review.json').write_text(json.dumps(review, indent=1, ensure_ascii=False), encoding='utf-8')
print(review['counts'])
low = sorted(review['assigned'], key=lambda x: x['score'])[:25]
for a in low:
    print('%.2f %-28s %-8s | %s || %s' % (a['score'], a['quantity'][:28], a['text'], a['old'][-60:], a['new'][-60:]))
if args.write:
    spec['occurrences'] = new_occs
    MAP.with_suffix('.yaml.bak_claude_r4').write_text(MAP.read_text(encoding='utf-8'), encoding='utf-8')
    MAP.write_text(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True, width=4000), encoding='utf-8')
    print('written', MAP)

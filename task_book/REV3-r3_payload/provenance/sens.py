# -*- coding: utf-8 -*-
"""Does the synthetic known-answer case catch each deviation seen in the three earlier attempts?  One copy of
the reference script per deviation, each with exactly one rule broken; rows are compared with the reference."""
import io, os, re, subprocess, sys
sys.stdout.reconfigure(encoding="utf-8")
py = sys.argv[1]
src = io.open("b/ref_b.py", encoding="utf-8").read()
ref = io.open("b/table_b.txt", encoding="utf-8").read().splitlines()
DEV = {
 "1 floors also on Z": ('resonance_matrix(bz, mode_z, groups, include_q, k, dn, infl, 0.0, 0.0,',
                        'resonance_matrix(bz, mode_z, groups, include_q, k, dn, infl, floor_p, floor_w,'),
 "2 clipping scaled by 1/sigma": ('    D = np.diag(sigma)\n    Mt = D @ M @ D\n', '    D = np.diag(1.0 / sigma)\n    Mt = D @ M @ D\n'),
 "3 second nuisance on eps_g0": ('J[q * s + 2, P + g] = Jm[q, 2, pindex("d", g)]', 'J[q * s + 2, P + g] = Jm[q, 2, 4 + g]'),
 "4 noise divided by 16 again": ('    N *= NOISE_FACTOR\n    M = F - k * N', '    N *= NOISE_FACTOR / 16.0\n    M = F - k * N'),
 "5 all events with the N2 background": ('(R["bs_J_all"] if use_all_events else R["bs_J"])[c]', 'R["bs_J"][c]'),
 "6 groups merged as 0+2 and 1+3": ('    return np.concatenate([jac[..., 0:6] + jac[..., 6:12],\n                           jac[..., 12:18] + jac[..., 18:24]], axis=-1)',
                                    '    return jac[..., 0:12] + jac[..., 12:24]'),
}
num = re.compile(r"(?<![A-Za-z_0-9])-?\d+\.\d+(?:e[-+]?\d+)?")
def group(line):
    m = re.match(r"^(R\d[a-h])", line)
    return m.group(1) if m else ("R7c" if re.match(r"^[0-9.e-]+ [0-9.]+ \|", line) else "other")
for name, (a, b) in DEV.items():
    assert src.count(a) == 1, name
    d = "dev" + name[0]
    os.makedirs(d, exist_ok=True)
    io.open(os.path.join(d, "s.py"), "w", encoding="utf-8").write(src.replace(a, b))
    r = subprocess.run([py, "-B", "s.py"], cwd=d, capture_output=True, text=True, encoding="utf-8")
    out = r.stdout.splitlines()
    if r.returncode != 0 or len(out) != len(ref):
        print(name, "| run failed or row count differs:", r.returncode, len(out), len(ref), (r.stderr or "")[-200:])
        continue
    hit = {}
    tot = 0
    for la, lb in zip(ref, out):
        xa, xb = [float(x) for x in num.findall(la)], [float(x) for x in num.findall(lb)]
        if len(xa) != len(xb):
            hit[group(la)] = hit.get(group(la), 0) + 1; tot += 1; continue
        n = sum(1 for p, q in zip(xa, xb) if abs(p - q) > max(1e-3, 5e-3 * abs(p)))
        if n:
            hit[group(la)] = hit.get(group(la), 0) + n; tot += n
    print("{:38s} | numbers that move beyond tolerance: {:4d} | by block: {}".format(name, tot, dict(sorted(hit.items()))))

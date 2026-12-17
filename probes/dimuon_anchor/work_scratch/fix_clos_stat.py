import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/closure_with_statistics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''def key(abseta, apt):
    return (round(0.5 * (abseta[0] + abseta[1]), 3), round(0.5 * (apt[0] + apt[1]), 3))''',
'''from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402


def key(abseta, apt):
    """(ieta, ipt) of a slice, using the anchor's own edges."""
    ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5*(abseta[0]+abseta[1]), side="right")-1,
                     0, len(ETA_EDGES)-2))
    ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5*(apt[0]+apt[1]), side="right")-1,
                     0, len(PT_EDGES)-2))
    return (ie, ip)''')
s = s.replace('''            k = key(r["abseta"], r["apt"]) if "abseta" in r else None
            if k is None or k not in a:
                continue
            ratio = r["sigma_sim"] / r["sigma_data"]''',
'''            k = (r["ieta"], r["ipt"]) if "ieta" in r else key(r["abseta"], r["apt"])
            if k not in a:
                continue
            ratio = r["sigma_sim_MeV"] / r["sigma_data_MeV"]''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched to the real field names")

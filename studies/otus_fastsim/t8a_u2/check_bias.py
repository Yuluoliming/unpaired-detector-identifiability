
import csv, sys, statistics as st
for name in sys.argv[1:]:
    rows = list(csv.DictReader(open(name)))
    w = [float(r["weight"]) for r in rows]
    pt = [float(r["onia_pt"]) for r in rows]
    print("==", name, "rows", len(rows))
    print(" weight: min %.3g max %.3g mean %.3f  distinct %d" % (min(w), max(w), st.mean(w), len(set(w))))
    print(" onia_pt: mean %.2f median %.2f  [15,inf) frac %.3f" % (st.mean(pt), st.median(pt), sum(1 for x in pt if x>=15)/len(pt)))
    # weight vs pT (rough correlation), and check no zero weights
    zw = sum(1 for x in w if x <= 0)
    hi = [ww for ww, p in zip(w, pt) if p > 15]; lo = [ww for ww, p in zip(w, pt) if p < 8]
    print(" zero/neg weights %d ; <w> pT>15 %.3g ; <w> pT<8 %.3g" % (zw, st.mean(hi) if hi else -1, st.mean(lo) if lo else -1))

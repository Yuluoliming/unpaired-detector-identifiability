from ssbkg import *
out = []
def P(*a): print(*a); out.append(" ".join(str(x) for x in a))
# test 1
rng = np.random.default_rng(1)
for r in ("Z", "J"):
    c, low, high, win, x = regions(r)
    nb = len(c)
    f = np.exp(-0.5 * ((c - SPEC[r]["M"]) / (0.1 * SPEC[r]["H"])) ** 2); f /= f.sum()
    t = 50 + 500 * rng.random(nb)
    Ns, k0, k1 = 1234.0, 0.7, 0.3
    d = Ns * f + (k0 + k1 * x) * t
    fm = low | high
    L = fit(d, t, f, fm, win, c, x, True)
    P(r, "T1 linear: expected", Ns, k0, k1, "got", L["co"], "chi2", L["chi2"])
    # const level: k1=0 data
    d0 = Ns * f + k0 * t
    K = fit(d0, t, f, fm, win, c, x, False)
    P(r, "T1 const (k1=0): expected", Ns, k0, "got", K["co"], "chi2", K["chi2"])
    K1 = fit(d, t, f, fm, win, c, x, False)
    P(r, "T1 const on k1=0.3 data: expected not recovered; got", K1["co"], "chi2", K1["chi2"])
# test 2
pt1 = [10, 3.5, 4, 20, 100, 6]; eta1 = [0.1, 0.1, 0.1, 2.39, 1.0, -0.5]
pt2 = [10, 10, 4, 20, 100, 4.0]; eta2 = [0.1, 0.1, 0.1, 2.39, 1.0, -0.7]
# pair1: pbar10, eta .1 -> ie0, ip2 -> 2 ; pair2: pt1=3.5 -> none; pair3: pbar 4 ->ip0, ie0 -> 0;
# pair4: pbar 20, eta 2.39 -> ie3 ip3 -> 18 ; pair5: pbar100 eta1.0 -> ie1 ip4 -> 9 ; pair6: pbar5 (edge) eta .6 (edge) -> ie1 (0.6 edge goes to the bin above) ip1 (5.0 edge) -> 6 (first hand expectation 11 was an arithmetic slip)
P("T2 expected", [2, -1, 0, 18, 9, 6], "got", cell_of(pt1, eta1, pt2, eta2).tolist())
P("T2 edge 200", cell_of([200], [0.1], [200], [0.1]).tolist(), "expected [-1]; pair at eta 2.39 pT 10 expected [17]", cell_of([10], [2.39], [10], [2.39]).tolist())
# test 3
b = np.array([2.0, 3.0, 5.0]); cc = np.array([1.0, 2.0, 4.0]); w = np.array([True, True, True])
cnt, mean, var = bkg_moments(b, cc, w)
P("T3 expected count 10 mean (2+6+20)/10=2.8 var (2*1.8^2+3*0.8^2+5*1.2^2)/10 =", (2*3.24+3*.64+5*1.44)/10, "got", cnt, mean, var)
open("known_answer_tests_output.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")

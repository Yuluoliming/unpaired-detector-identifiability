import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(old,new,tag):
    global s
    if old not in s: log.append(("MISS",tag)); return
    s = s.replace(old,new,1); log.append(("OK",tag))

CAV = (r"That comparison was computed with the superseded inverse boost "
       r"(\S\ref{sec:boostfix}); both arms are being re-derived and no ranking is "
       r"claimed here.")

rep(r"""closes 14 of its 21 out-of-sample slices (67\%) against 18 of 24 (75\%) for the
neural response, with its per-bin loss larger by a factor of about 110
(Section~\ref{sec:rochester}). The bin lists differ slightly (35 versus 36
slices), and the comparison statistic is the mass lineshape --- the one quantity
that Section~\ref{sec:boundary} shows cannot separate the single-muon""",
r"""closes a comparable number of out-of-sample slices to the neural response and has
a larger per-bin loss on the fitted region (Section~\ref{sec:rochester}). """ + CAV + r"""
The bin lists differ slightly (35 versus 36 slices), and the comparison statistic
is the mass lineshape --- the one quantity that Section~\ref{sec:boundary} shows
cannot separate the single-muon""",
    "intro rochester")

rep(r"""tail budget (\texttt{rochester\_baseline.json}), its five free parameters close
13 of the 14 in-sample $J/\psi$ slices that its binning produces, 9 of 11
$\psi(2S)$ and 5 of 10 $\Upsilon(1S)$: 14 of 21 out-of-sample slices within 10\%
(67\%) against 18 of 24 (75\%) for the neural response, with a per-bin loss
larger by a factor of about 110 on the fitted region. Two caveats keep this from
being a like-for-like ranking: the bin lists differ (35 versus 36 slices, hence
21 versus 24 out-of-sample), the parameters were fitted to our own anchors rather
than taken from the published CMS tune, and the comparison statistic is the mass
lineshape --- the one quantity Section~\ref{sec:boundary} shows cannot separate
the single-muon momentum and angular resolutions. What the exercise does""",
r"""tail budget (\texttt{rochester\_baseline.json}), its five free parameters close
the great majority of the in-sample $J/\psi$ slices that its binning produces, a
comparable fraction of the $\psi(2S)$ slices, and about half of $\Upsilon(1S)$.
Its per-bin loss on the fitted region is larger than the network's. """ + CAV + r"""
Three further caveats keep this from being a like-for-like ranking: the bin lists
differ (35 versus 36 slices), the parameters were fitted to our own anchors rather
than taken from the published CMS tune, and the comparison statistic is the mass
lineshape --- the one quantity Section~\ref{sec:boundary} shows cannot separate
the single-muon momentum and angular resolutions. What the exercise does""",
    "rochester section")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,tag in log: print(f"  {st:5s} {tag}")

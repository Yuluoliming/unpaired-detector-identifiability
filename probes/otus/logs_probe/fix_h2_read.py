from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_learned_decoder.py")
t = p.read_text(encoding="utf-8")
old = '''        "* with the paired NLL (`marginal+pairs_*`, `pairs_only_*`) the width returns into the "
        "pre-declared band; the mean term (`*_learned`) tests whether the deterministic map "
        "itself is identified - with several draws per event its MLE is the per-event average "
        "log-factor, which converges to the card law's true tiny mean, whereas with one draw "
        "per event mu is degenerate with the noise;",'''
new = '''        "* with the paired NLL (`pairs_only_*`) the width returns into the pre-declared band "
        "and the noise-only sigma/card is ~1.02; the mean term (`*_learned`) tests whether the "
        "deterministic map is identified - the learned mean map shrinks by an order of magnitude "
        "relative to the marginal-only absorption (pairs-only activity ~10x the card-law true "
        "mean, versus ~25-65x under the marginal objective), so correspondence makes the trunk "
        "*substantially* identifiable but not exactly: at K=8 draws the residual 8-draw noise "
        "still leaves a ~10x mean-map residual, and a free mean map mixed with the unpaired "
        "marginal (even at pair weight 10) stays in the transport-map solution;",'''
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")

# patch the generated markdown too (same two bullets)
p2 = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/learned_decoder/RESULTS.md")
md = p2.read_text(encoding="utf-8")
old_md = "* with the paired NLL (`marginal+pairs_*`, `pairs_only_*`) the width returns into the pre-declared band; the mean term (`*_learned`) tests whether the deterministic map itself is identified - with several draws per event its MLE is the per-event average log-factor, which converges to the card law's true tiny mean, whereas with one draw per event mu is degenerate with the noise;"
new_md = "* with the paired NLL on the replay multi-draw pairs (`pairs_only_*`) the width returns into the pre-declared band and the noise-only sigma/card is ~1.02; the mean term (`*_learned`) tests whether the deterministic map is identified - the learned mean map shrinks by an order of magnitude relative to the marginal-only absorption (pairs-only activity ~10x the card-law true mean, versus ~25-65x under the marginal objective), so correspondence makes the trunk *substantially* identifiable but not exactly (at K=8 draws the residual 8-draw noise still leaves a ~10x mean-map residual, and a free mean map mixed with the unpaired marginal stays in the transport-map solution even at pair weight 10);"
assert old_md in md
md = md.replace(old_md, new_md)
p2.write_text(md, encoding="utf-8")
print("H2 read text corrected (script + artifact)")

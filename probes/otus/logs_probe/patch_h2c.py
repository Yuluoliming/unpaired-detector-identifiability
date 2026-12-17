from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_learned_decoder.py")
t = p.read_text(encoding="utf-8")
t = t.replace('''        "marginal+pairs_learned",
        "marginal+pairs_shuffled",''',
'''        "marginal+pairs_learned",
        "marginal+pairs_learned_strong",
        "marginal+pairs_shuffled",''')
t = t.replace('''        f"*created 2026-10-19; seeds {seeds}; N={budget} nested pairs; known-K Delphes bench "''',
'''        f"*created 2026-10-19; seeds {seeds}; paired training on replay draws "
        f"({args.pair_events} events x {args.draws_per_event} draws); known-K Delphes bench "''')
t = t.replace('''        "* with the paired NLL (`marginal+pairs_*`, `pairs_only_*`) the width returns into the "
        "pre-declared band; with the mean term the learned trunk's mean map shrinks towards the "
        "card law's true (tiny) mean, i.e. the full decoder is learnable **when correspondence "
        "is present**;",''',
'''        "* with the paired NLL (`marginal+pairs_*`, `pairs_only_*`) the width returns into the "
        "pre-declared band; the learned-mean arms additionally show whether the deterministic "
        "map can be identified: with several detector draws per event its mean map should shrink "
        "towards the card law's true (tiny) mean, i.e. the full decoder is learnable **when "
        "correspondence is present**; with one draw per event the mean is degenerate with the "
        "noise and the trunk can absorb the pair residuals instead (that is why the pairs here "
        "use the replay's multi-draw structure);",''')
t = t.replace('''        f"({args.pair_events} events x {args.draws_per_event} draws); known-K Delphes bench "
        f"(not CMS). Total width''', '''        f"({args.pair_events} events x {args.draws_per_event} draws); known-K Delphes bench "
        f"(not CMS). Total width''')
p.write_text(t, encoding="utf-8")
print("markdown patched")

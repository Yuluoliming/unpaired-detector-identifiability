from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_learned_decoder.py")
t = p.read_text(encoding="utf-8")

# weight parameter in train_pairs
old = '''def train_pairs(decoder, encoder, data, indices, seed, config, *,
                marginal_batches: bool, epochs: int, lr: float, mean_term: bool,
                reco: np.ndarray | None = None):'''
new = '''def train_pairs(decoder, encoder, data, indices, seed, config, *,
                marginal_batches: bool, epochs: int, lr: float, mean_term: bool,
                reco: np.ndarray | None = None, weight: float = 1.0):'''
assert old in t
t = t.replace(old, new, 1)
t = t.replace('''            indices, 1.0, seed, config,
            epochs=int(epochs), lr=float(lr), marginal_batches=marginal_batches,''',
'''            indices, float(weight), seed, config,
            epochs=int(epochs), lr=float(lr), marginal_batches=marginal_batches,''')

# continuations: pass replay pairs, add strong arm
old = '''            # Q5-recipe continuations
            for key, base_decoder, base_encoder, mean_term in (
                ("marginal+pairs_identity", identity_marginal, identity_encoder, False),
                ("marginal+pairs_learned", learned_marginal, learned_encoder, True),
            ):
                decoder = copy.deepcopy(base_decoder)
                encoder = copy.deepcopy(base_encoder)
                train_pairs(decoder, encoder, data, pair_indices, seed, config,
                            marginal_batches=True, epochs=config["finetune_epochs"],
                            lr=float(config["finetune_lr"]), mean_term=mean_term)
                arms[key] = decoder'''
new = '''            # Q5-recipe continuations
            for key, base_decoder, base_encoder, mean_term, weight in (
                ("marginal+pairs_identity", identity_marginal, identity_encoder, False, 1.0),
                ("marginal+pairs_learned", learned_marginal, learned_encoder, True, 1.0),
                ("marginal+pairs_learned_strong", learned_marginal, learned_encoder, True,
                 float(args.strong_weight)),
            ):
                decoder = copy.deepcopy(base_decoder)
                encoder = copy.deepcopy(base_encoder)
                train_pairs(decoder, encoder, data, pair_indices, seed, config,
                            marginal_batches=True, epochs=config["finetune_epochs"],
                            lr=float(config["finetune_lr"]), mean_term=mean_term,
                            reco=pairs_reco, weight=weight)
                arms[key] = decoder'''
assert old in t
t = t.replace(old, new, 1)

# arguments
old = '''    parser.add_argument("--epoch-scale", type=float, default=1.0,'''
new = '''    parser.add_argument("--pair-events", type=int, default=1000,
                        help="truth events used for paired training (replay draws)")
    parser.add_argument("--draws-per-event", type=int, default=8,
                        help="detector draws per truth event in the paired arms")
    parser.add_argument("--strong-weight", type=float, default=10.0,
                        help="pair weight for the learned-mean strong arm")
    parser.add_argument("--epoch-scale", type=float, default=1.0,'''
assert old in t
t = t.replace(old, new, 1)

# settings payload
t = t.replace('''            "pair_budget": budget,''',
'''            "pair_events": int(args.pair_events),
            "draws_per_event": int(args.draws_per_event),
            "n_pairs": int(len(pairs_truth)) if samples else None,
            "pair_weight": 1.0,
            "strong_pair_weight": float(args.strong_weight),''')
t = t.replace('''        "settings": {
            "pair_events": int(args.pair_events),
            "draws_per_event": int(args.draws_per_event),
            "n_pairs": int(len(pairs_truth)) if samples else None,
            "pair_weight": 1.0,
            "strong_pair_weight": float(args.strong_weight),
            "pair_budget": budget,''', '''        "settings": {
            "pair_events": int(args.pair_events),
            "draws_per_event": int(args.draws_per_event),
            "strong_pair_weight": float(args.strong_weight),''')
p.write_text(t, encoding="utf-8")
print("H2 patched (multi-draw pairs, strong arm)")

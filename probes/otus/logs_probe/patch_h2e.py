from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_learned_decoder.py")
t = p.read_text(encoding="utf-8")
old = '''def train_pairs(decoder, encoder, data, indices, seed, config, *,
                marginal_batches: bool, epochs: int, lr: float, mean_term: bool,
                reco: np.ndarray | None = None, weight: float = 1.0):'''
new = '''def train_pairs(decoder, encoder, data, indices, seed, config, *,
                marginal_batches: bool, epochs: int, lr: float, mean_term: bool,
                truth: np.ndarray | None = None, reco: np.ndarray | None = None,
                weight: float = 1.0):'''
assert old in t
t = t.replace(old, new, 1)
t = t.replace('''            decoder, encoder, data["standardizer"], data["train_truth"],
            data["train_reco"] if reco is None else reco,''',
'''            decoder, encoder, data["standardizer"],
            data["train_truth"] if truth is None else truth,
            data["train_reco"] if reco is None else reco,''')
t = t.replace('train_pairs(identity_only, None, data, pair_indices, seed, config, reco=pairs_reco,',
              'train_pairs(identity_only, None, data, pair_indices, seed, config, truth=pairs_truth, reco=pairs_reco,')
t = t.replace('train_pairs(learned_only, None, data, pair_indices, seed, config, reco=pairs_reco,',
              'train_pairs(learned_only, None, data, pair_indices, seed, config, truth=pairs_truth, reco=pairs_reco,')
t = t.replace('''                            lr=float(config["finetune_lr"]), mean_term=mean_term,
                            reco=pairs_reco, weight=weight)''',
'''                            lr=float(config["finetune_lr"]), mean_term=mean_term,
                            truth=pairs_truth, reco=pairs_reco, weight=weight)''')
t = t.replace('''                        lr=float(config["finetune_lr"]), mean_term=True, reco=reco_shuffled)''',
'''                        lr=float(config["finetune_lr"]), mean_term=True,
                        truth=pairs_truth, reco=reco_shuffled)''')
p.write_text(t, encoding="utf-8")
print("truth wiring patched")

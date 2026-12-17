from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_learned_decoder.py")
t = p.read_text(encoding="utf-8")
old = '''def train_pairs(decoder, encoder, data, indices, seed, config, *,
                marginal_batches: bool, epochs: int, lr: float, mean_term: bool):
    original = q5.paired_nll
    if mean_term:
        q5.paired_nll = paired_nll_with_mean
    try:
        return q5.train_paired(
            decoder, encoder, data["standardizer"], data["train_truth"], data["train_reco"],
            indices, 1.0, seed, config,
            epochs=int(epochs), lr=float(lr), marginal_batches=marginal_batches,
        )
    finally:
        q5.paired_nll = original'''
new = '''def train_pairs(decoder, encoder, data, indices, seed, config, *,
                marginal_batches: bool, epochs: int, lr: float, mean_term: bool,
                reco: np.ndarray | None = None):
    original = q5.paired_nll
    if mean_term:
        q5.paired_nll = paired_nll_with_mean
    try:
        return q5.train_paired(
            decoder, encoder, data["standardizer"], data["train_truth"],
            data["train_reco"] if reco is None else reco,
            indices, 1.0, seed, config,
            epochs=int(epochs), lr=float(lr), marginal_batches=marginal_batches,
        )
    finally:
        q5.paired_nll = original'''
assert old in t
t = t.replace(old, new, 1)
old = '''            train_pairs(shuffled_decoder, shuffled_encoder, data, pair_indices, seed, config,
                        marginal_batches=True, epochs=config["finetune_epochs"],
                        lr=float(config["finetune_lr"]), mean_term=True)'''
new = '''            train_pairs(shuffled_decoder, shuffled_encoder, data, pair_indices, seed, config,
                        marginal_batches=True, epochs=config["finetune_epochs"],
                        lr=float(config["finetune_lr"]), mean_term=True, reco=reco_shuffled)'''
assert old in t
t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8")
print("H2 shuffled control fixed")

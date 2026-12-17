from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/known_k_learned_decoder.py")
t = p.read_text(encoding="utf-8")

# 1) pair data from REPLAY draws (multiple draws per event) so the mean map is identifiable
old = '''        rng = np.random.default_rng(20261019 + sum(ord(char) for char in sample))
        pair_indices = np.sort(rng.permutation(n_train)[: min(budget, n_train)])
        shuffle_map = rng.permutation(n_train)
        reco_shuffled = data["train_reco"][shuffle_map]
        sigma_init = q5.card_rms_sigma_init(data["train_truth"])'''
new = '''        rng = np.random.default_rng(20261019 + sum(ord(char) for char in sample))
        # Pairs: the replay groups give many detector draws of the SAME truth event. A learned
        # deterministic mean map is degenerate with the noise when each event has only one
        # draw (mu and eps trade off row by row); with several draws per event the mean is
        # estimable as the per-event average log-factor, so the paired arms use that replay
        # structure (K draws x N events), not the single-draw split pairs.
        replay = bc.load_replay(sample, split=bc.SPLIT_TRAIN)
        matched = bc.replay_matched_mask(replay)
        truth_all = replay["truth"]
        reco_all = replay["reco"]
        usable = np.flatnonzero(matched.sum(axis=0) >= args.draws_per_event)
        chosen = rng.permutation(usable)[: min(args.pair_events, len(usable))]
        pairs_truth: list[np.ndarray] = []
        pairs_reco: list[np.ndarray] = []
        for event_index in chosen:
            draws = np.flatnonzero(matched[:, event_index])[: args.draws_per_event]
            for draw in draws:
                pairs_truth.append(truth_all[event_index])
                pairs_reco.append(reco_all[draw, event_index])
        pairs_truth = np.asarray(pairs_truth, dtype=np.float64)
        pairs_reco = np.asarray(pairs_reco, dtype=np.float64)
        pair_indices = np.arange(len(pairs_truth), dtype=np.int64)
        shuffle_map = rng.permutation(len(pairs_truth))
        reco_shuffled = pairs_reco[shuffle_map]
        sigma_init = q5.card_rms_sigma_init(pairs_truth)'''
assert old in t
t = t.replace(old, new, 1)

# 2) use pairs_truth/pairs_reco in all paired calls
t = t.replace('data, pair_indices, seed, config,\n                        marginal_batches=False, epochs=config["supervised_epochs"],',
              'data, pair_indices, seed, config, reco=pairs_reco,\n                        marginal_batches=False, epochs=config["supervised_epochs"],')
t = t.replace('train_pairs(identity_only, None, data, pair_indices, seed, config, reco=pairs_reco,',
              'train_pairs(identity_only, None, data, pair_indices, seed, config, reco=pairs_reco,')
p.write_text(t, encoding="utf-8")
print("patch step 1 done")

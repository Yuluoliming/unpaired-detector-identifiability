"""Make reproduce.sh build the model the paper actually delivers.

The training block was pinned to the v17 configuration (sig_hi-bc 0.35, no mean bound) and
to --components 3, which was a no-op at the time but is now meaningful -- so running the
script today builds k = 3 models with a loose angular cap, which is neither the old
delivery nor the current one. The closure block then reads v10/v12/v13 checkpoints that no
longer correspond to any number in the paper.

This replaces both blocks with the arms the paper cites on the delivered configuration:
    v26_meanlim   the delivered model (k=2, cap 0.01, mean hinge)
    v29_seed{1,2} seed replication
    v29_prior     prior-reweighted truth route
    v29_withz     the Z ablation
    v29_ftail*    the tail sweep
    v22_tight     the shape ablation (cap 0.01, no mean hinge)
"""
import pathlib

p = pathlib.Path("reproduce.sh")
s = p.read_text(encoding="utf-8")

start = s.index("  run \"$PY\" code/ml/fit_anchors_v2.py --regions jpsi,z --steps 900 \\")
end = s.index("# ---------------------------------------------------------------- 4. closure")
new_train = '''  CFG="--components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \\
       --w-mean 200 --mean-limit-bc 0.002 --ftail 0.06"

  # the delivered model
  run "$PY" code/ml/fit_anchors_v2.py --regions jpsi --steps 900 --n-pairs 200000 \\
      $CFG --truth-source data --seed 0 --tag v26_meanlim
  # seed replication
  for s in 1 2; do
    run "$PY" code/ml/fit_anchors_v2.py --regions jpsi --steps 900 --n-pairs 200000 \\
        $CFG --truth-source data --seed "$s" --tag "v29_seed$s"
  done
  # the second truth route
  run "$PY" code/ml/fit_anchors_v2.py --regions jpsi --steps 900 --n-pairs 200000 \\
      $CFG --truth-source prior_rw --seed 0 --tag v29_prior
  # the Z ablation: the position bins restored
  run "$PY" code/ml/fit_anchors_v2.py --regions jpsi,z --steps 900 --n-pairs 200000 \\
      $CFG --truth-source data --seed 0 --tag v29_withz
  # the tail-budget sweep
  for ft in 0.02 0.04 0.08; do
    tag=$(echo "$ft" | sed 's/\\.//')
    run "$PY" code/ml/fit_anchors_v2.py --regions jpsi --steps 900 --n-pairs 200000 \\
        $CFG --ftail "$ft" --truth-source data --seed 0 --tag "v29_ftail${tag}"
  done
  # the shape ablation: tight cap without the mean hinge
  run "$PY" code/ml/fit_anchors_v2.py --regions jpsi --steps 900 --n-pairs 200000 \\
      --components 2 --sig-hi-a 0.06 --sig-hi-bc 0.01 --mu-err 0.045 --w-skew 0 \\
      --w-mean 0 --ftail 0.06 --truth-source data --seed 0 --tag v22_tight
fi

'''
s = s[:start] + new_train + s[end:]

# closure block: read the arms that now exist
cstart = s.index('  need results/ml/neural_response_v10_fixedboost.pt')
cend = s.index("# ---------------------------------------------------------------- 5. analyses")
new_closure = '''  need results/ml/neural_response_v26_meanlim.pt
  run "$PY" code/ml/validate_hist.py \\
      --ckpt results/ml/neural_response_v26_meanlim.pt \\
      --kin-cap 16000000 --out results/ml/v26_meanlim
  for t in v22_tight v29_seed1 v29_seed2 v29_prior v29_withz \\
           v29_ftail002 v29_ftail004 v29_ftail008; do
    run "$PY" code/ml/validate_hist.py \\
        --ckpt "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_${t}.pt" \\
        --kin-cap 16000000 --out "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/${t}"
  done
fi

'''
s = s[:cstart] + new_closure + s[cend:]

p.write_text(s, encoding="utf-8", newline="\n")
print("reproduce.sh now builds and closes the arms the paper cites")

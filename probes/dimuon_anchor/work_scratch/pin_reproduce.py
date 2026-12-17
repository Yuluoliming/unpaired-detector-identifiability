"""Pin the training configuration in reproduce.sh, and add the v22 ablation arm.

The delivered v17 is reproduced by the CURRENT defaults (components=3, sig_hi_bc=0.35,
mu_err=0.045, w_skew=0), so reproduce.sh would still work -- but it would work by
accident. If any default changes, the script silently produces a different model and the
paper's numbers stop being reproducible. Every value is written explicitly.

The v22 arm is added because the paper's trade-off table cites it.
"""
import pathlib

p = pathlib.Path("reproduce.sh")
s = p.read_text(encoding="utf-8")

n = s.count("--sig-hi-a 0.06 --ftail 0.06")
s = s.replace("--sig-hi-a 0.06 --ftail 0.06",
              "--sig-hi-a 0.06 --sig-hi-bc 0.35 --components 3 "
              "--mu-err 0.045 --w-skew 0 --ftail 0.06")
print(f"pinned the configuration in {n} training invocations")

# the v22 ablation arm, right after the delivered jpsi arm
anchor = '  run "$PY" code/ml/fit_anchors_v2.py --regions jpsi --steps 900 \\\n'
i = s.find(anchor)
assert i != -1, "delivered jpsi arm not found"
end = s.find("\n\n", i)
block = ('\n  # the shape ablation cited by the peak-shape table: a tight angular cap\n'
         '  run "$PY" code/ml/fit_anchors_v2.py --regions jpsi --steps 900 \\\n'
         '      --n-pairs 200000 --sig-hi-a 0.06 --sig-hi-bc 0.01 --components 3 \\\n'
         '      --mu-err 0.045 --w-skew 0 --ftail 0.06 --truth-source data \\\n'
         '      --seed 0 --tag v22_tight\n')
s = s[:end] + block + s[end:]
p.write_text(s, encoding="utf-8", newline="\n")
print("v22 ablation arm added")

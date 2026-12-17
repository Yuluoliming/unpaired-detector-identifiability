"""Close the last open item: reproduce.sh has now been run end to end.

Two statements in the repository were true this morning and are not any more:

  * PAPER_REVIEW.md said reproduce.sh had been syntax-checked but never run from a clean
    checkout;
  * AUDIT.md's round 5 said the same thing.

Running it found a real defect first time through: the script passed --steps 900 while
every arm the paper quotes was trained at the 700-step default, so the script built a
different model. With that pinned, train and closure both complete and all nine arms
reproduce their numbers exactly.
"""
import pathlib

review = pathlib.Path("PAPER_REVIEW.md")
s = review.read_text(encoding="utf-8")
old = """- That the numbers are reproducible on another machine: `reproduce.sh` has been
  syntax-checked and its flags pinned, but not run end to end from a clean checkout."""
new = """- That the numbers are reproducible on another machine. `reproduce.sh` HAS now been run
  end to end for the `train` and `closure` stages, and all nine arms reproduced their
  slice counts exactly. What that does not cover is a different machine: the runs here
  are on this host, and a step-count mismatch was the one thing that broke reproduction
  the first time it was tried, so a clean-checkout run is still the missing test."""
assert old in s, "review caveat not found"
s = s.replace(old, new, 1)
review.write_text(s, encoding="utf-8", newline="\n")
print("PAPER_REVIEW.md caveat updated")

audit = pathlib.Path("AUDIT.md")
a = audit.read_text(encoding="utf-8")
a += """

---

## Round 6 -- running the reproduction script for the first time

The deliverable had been assembled by running each script by hand. `reproduce.sh` had only
ever been syntax-checked.

| finding | evidence | disposition |
| --- | --- | --- |
| the script passed `--steps 900` while every arm the paper quotes was trained at the 700-step default | v26 at 900 steps closes 20/36 where the shipped one closes 21/36 | step count pinned to 700 in all six training invocations |
| the closure stage read v10 / v12 / v13 checkpoints that correspond to no number in the paper | `reproduce.sh` closure block | rewritten to close the nine arms the paper cites |
| the training block built arms at `sig_hi_bc 0.35`, the pre-v26 configuration | training block | rewritten to the delivered configuration |
| after pinning, all nine arms reproduce exactly | `work/check_reproducibility.py`, delta 0 on every arm | the pipeline is deterministic |
| three paper-cited artifacts had no generator (`corrected_split`, `two_truth_routes`, `seed_scatter`) | absent from `code/` | generator added: `code/ml/make_closure_summaries.py` |
"""
audit.write_text(a, encoding="utf-8", newline="\n")
print("AUDIT.md round 6 appended")

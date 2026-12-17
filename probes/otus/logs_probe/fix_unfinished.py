from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old = """* Q7 (staged/re-weighted objective) was pre-declared in the plan after Q5 and run as a
  separate script; its pre-declared hypothesis was refuted (kept in the record) and its
  reset-arm recipe is post-hoc pending a different-seed replication on the bench."""
new = """* Q7 (staged/re-weighted objective) was pre-declared after Q5; its pre-declared hypothesis
  was refuted (kept in the record) and its reset-arm recipe is post-hoc. Q8 replicated that
  recipe across two further random-init families (pre-declared read supported) - so the
  bench-side evidence for the next CMS arm is complete; what remains is the CMS-side paired
  sample and the implementation in `scripts_joint/joint_trainer.py`."""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("unfinished bullet updated")

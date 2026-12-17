from pathlib import Path
p = Path("memory.md")
t = p.read_text(encoding="utf-8")
old = """Marginal-only decoder conditional width ratio **0.127** (deterministic decoder - no
stochastic channel; the transferable statement is the sign, not the magnitude)."""
new = """Marginal-only decoder conditional width ratio **0.127** (the learned per-muon stochastic
width channel, `SigmaDecoder`, collapsed to its lower clamp - the same amplitude collapse as
the CMS arm, more extreme)."""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("memory Q5 correction applied")

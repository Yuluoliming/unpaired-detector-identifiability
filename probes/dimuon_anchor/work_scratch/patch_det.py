import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/neural_response.py")
s = p.read_text(encoding="utf-8")
old = """        comp = torch.distributions.Categorical(logits=w).sample()"""
new = """        # torch.distributions.Categorical.sample() ignores the generator and uses
        # the global RNG, which made results vary between identical runs (an
        # Upsilon pass count of 7 vs 6 on the SAME checkpoint). multinomial
        # honours the generator, so the whole pipeline becomes reproducible.
        comp = torch.multinomial(torch.exp(w), 1, generator=generator).squeeze(-1)"""
assert old in s, "pattern not found"
s = s.replace(old, new)
p.write_text(s, encoding="utf-8", newline="\n")
print("patched determinism")

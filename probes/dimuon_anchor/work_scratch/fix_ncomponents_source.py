"""Make n_components actually determine the mixture size, everywhere at once.

NeuralResponse ignored n_components because the ladder decided k. Two loaders -- the
trainer's and FastSimulator's -- pass a component count inferred from the checkpoint, and
both were silently building a two-component model. The result was that no checkpoint with
k != 2 could be loaded at all:

    size mismatch for head_w.bias: copying a param with shape torch.Size([3]) from
    checkpoint, the shape in current model is torch.Size([2])

Fixing it at the source: when no explicit ladder is given, derive it from n_components.
The two-component default is preserved, so every existing checkpoint still loads.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/neural_response.py")
s = p.read_text(encoding="utf-8")

s = s.replace('DEFAULT_LADDER = (1.0, 1.5)',
              'DEFAULT_LADDER = None   # None means "derive from n_components"', 1)

old = '''        self.d = 3
        self.hidden = hidden
        ladder = torch.as_tensor(scale_ladder, dtype=torch.float32)
        self.k = int(ladder.numel())
        # the ladder defines the number of components; n_components is accepted
        # only for backward compatibility and is ignored if it disagrees'''
new = '''        self.d = 3
        self.hidden = hidden
        if scale_ladder is None:
            # derive the ladder from the requested count, so n_components is meaningful
            # everywhere a loader infers it from a checkpoint
            k_req = int(n_components) if n_components else 2
            scale_ladder = tuple(1.0 + 0.5 * i for i in range(max(1, k_req)))
        ladder = torch.as_tensor(scale_ladder, dtype=torch.float32)
        self.k = int(ladder.numel())
        if n_components is not None and int(n_components) != self.k:
            raise ValueError(
                f"n_components={n_components} disagrees with len(scale_ladder)={self.k}")'''
assert old in s, "init block not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("n_components now determines k when no ladder is given")

"""A conditional discriminator for the unpaired setting.

Why this mechanism, and why it is not covered by the non-identifiability result
---------------------------------------------------------------------------
`docs/non_identifiability_2026-10-04.md` proves that a POOLED distributional
distance between the decoded and the observed x is invariant under remixing the
response's deterministic and stochastic parts. A discriminator that sees the
PAIR (z, x) is not pooled - it can condition on z - so it is not covered by that
proof, which is why it is the one mechanism of the three that does not rest on a
scalar moment of the response.

Four rounds of this goal (sections 1.58-1.60) tried scalar functionals of the
injected amplitude - the per-event mean, then the batch RMS - and each time the
delivered peak tracked a different statistic than the one being constrained. The
measured conclusion was that the peak obeys the whole per-event amplitude
DISTRIBUTION, not a moment of it. A conditional discriminator is the natural
instrument for a distribution.

How both classes are built WITHOUT paired data
----------------------------------------------
Two batches are drawn independently, which is exactly what unpaired training
already does:

    positive   (z_i, D(z_i))        - the model's own output for its own z
    negative   (z_i, x_j),  j != i  - an observation that does NOT belong to z_i

Both classes have the same marginals in x up to the model's own error - WHICH IS NOT
ZERO. This is the caveat that decides how the arm may be read, and the original version
of this docstring got it wrong by claiming that a discriminator which learns the task
is "therefore measuring is this x consistent with this z".

The optimal critic for this objective is a function of the MARGINAL pair (q(z), p(z)),
not of the conditional. Substituting `x2 = x` in the argument below shows it: at x2 = x
the conditional cancels and the critic reduces to q(z)/p(z), a marginal ratio. Since the
decoder's output is narrower than the real data (measured: a 1S peak of 0.73-1.0 times
the CMS width depending on the arm), that marginal ratio is NOT 1, so a marginal-only
shortcut is available and the observed accuracy does not distinguish it from a
conditional signal.

  P(positive | z, x) = p(z) q(x|z) / [p(z) q(x|z) + q(z) p(x)]

  at x2 = x:   x2 q(x2|z) / [x2 q(x2|z) + q(z) x2] = q(x|z) / [q(x|z) + q(z)]

What the arm therefore measures, and all it may be called: a DEPENDENCY CONTRAST. It
tests whether the model's (z, D(z)) pairing is more identifiable than a random one. It
does not establish that the dependency it found is the true detector response, and the
accuracy band (0.5, 0.95) rules out the two degenerate ends without ruling in the
middle. The `positive`/`negative` labels below name the classes this objective actually
builds, not "real" and "fake" observations, which this unpaired setting does not have.

MEASURED AVAILABILITY OF THE SHORTCUT. The marginal ratio p_decoded(sigma_1S) /
p_CMS(sigma_1S) at the Upsilon 1S, per arm, from
`upsilon_component_response/component_response.json`:

  arm                model peak / CMS   marginal ratio
  MeanOn                    0.983           0.983
  Struct180                 0.817           0.817
  Std180                    0.782           0.782
  kneeAmpGAN itself         0.729           0.729
  kneeAmp (reference)       1.007           1.007
  kneeShape                 1.718           1.718

Every arm sits between 0.73 and 1.72, so a marginal-only critic has substantial
separating power in all of them, including the GAN arm at 0.729. The accuracy band the
arm reported (0.64-0.87) is therefore consistent with a pure marginal shortcut, and the
arm may not be cited as evidence that conditional structure was learned.

Recorded caveat, so the arm's readout carries it
------------------------------------------------
In the unpaired regime the negative `x_j` is a real observation while the positive
`D(z_i)` is the model's reconstruction of a DIFFERENT event. A sufficiently
powerful discriminator can therefore win on the marginal difference alone (the
decoder's output need not match the observed x distribution), which would train
it to police the marginals rather than the conditional. That is why
`discriminator_accuracy` is a pre-declared readout: at ~1.0 the discriminator has
found a shortcut and its gradient is not about the conditional; at ~0.5 it has
learned nothing. The usable middle is where the conditional signal lives.
"""

from __future__ import annotations


import torch


class ConditionalDiscriminator(torch.nn.Module):
    """Small MLP scoring whether an observation is consistent with a latent code."""

    def __init__(self, *,
                 z_dim: int = 8,
                 x_dim: int = 8,
                 hidden: int = 64,
                 depth: int = 2,
                 z_scale: float = 1.0,
                 x_scale: float = 1.0):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.z_dim = int(z_dim)
        self.x_dim = int(x_dim)
        layers: list[torch.nn.Module] = []
        previous = self.z_dim + self.x_dim
        for _ in range(int(depth)):
            layers.extend([torch.nn.Linear(previous, int(hidden)), torch.nn.LeakyReLU(0.2)])
            previous = int(hidden)
        layers.append(torch.nn.Linear(previous, 1))
        self.net = torch.nn.Sequential(*layers)
        # Scales are plain attributes so they can be set from the data's own
        # measured dispersions without becoming part of a state_dict.
        self.register_buffer("z_scale_buf", torch.tensor(float(z_scale)))
        self.register_buffer("x_scale_buf", torch.tensor(float(x_scale)))

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Logits, shape (n,)."""
        joined = torch.cat([z / self.z_scale_buf, x / self.x_scale_buf], dim=-1)
        return self.net(joined).squeeze(-1)


class ConditionalDiscriminatorTrainer:
    """Owns the discriminator, its optimiser, and the two adversarial updates.

    Kept outside the model so the generator's optimiser, its scheduler and its
    parameter list are untouched by this term.
    """

    def __init__(self, model, *, z_dim: int = 8, x_dim: int = 8, hidden: int = 64,
                 depth: int = 2, lr: float = 2e-4, z_scale: float = 1.0,
                 x_scale: float = 1.0, weight: float = 0.0,
                 device: torch.device | None = None):
        self.weight = float(weight)
        self.device = device or torch.device("cpu")
        self.discriminator = ConditionalDiscriminator(
            z_dim=z_dim, x_dim=x_dim, hidden=hidden, depth=depth,
            z_scale=z_scale, x_scale=x_scale,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=float(lr))
        self.last_detail: dict[str, float] = {}
        # keep a reference only for shape checks; never registered as a submodule
        self._model = model

    # -- the two updates ------------------------------------------------------
    def discriminator_loss(self, z: torch.Tensor, x: torch.Tensor,
                           x_fake: torch.Tensor) -> torch.Tensor:
        """Binary cross-entropy separating (z, x_fake) from a SHIFTED pairing.

        ``x`` is an independent batch, so `(z_i, x_i)` is a mismatched pair and is
        the negative class; `(z_i, x_fake_i)` is the model's own consistent pair
        and is the positive class. Using a shift rather than a random permutation
        guarantees every negative is genuinely mismatched.
        """
        if x.shape[0] < 2:
            raise ValueError("the discriminator needs at least two events per batch")
        shifted = torch.roll(x, shifts=1, dims=0)
        real_logits = self.discriminator(z, shifted)
        fake_logits = self.discriminator(z, x_fake.detach())
        real_targets = torch.zeros_like(real_logits)
        fake_targets = torch.ones_like(fake_logits)
        loss = 0.5 * (
            torch.nn.functional.binary_cross_entropy_with_logits(real_logits, real_targets)
            + torch.nn.functional.binary_cross_entropy_with_logits(fake_logits, fake_targets)
        )
        with torch.no_grad():
            accuracy = 0.5 * (
                (real_logits < 0).float().mean() + (fake_logits > 0).float().mean()
            )
            self.last_detail = {
                "discriminator_loss": float(loss.detach().cpu()),
                "discriminator_accuracy": float(accuracy.cpu()),
                "real_logit_mean": float(real_logits.detach().mean().cpu()),
                "fake_logit_mean": float(fake_logits.detach().mean().cpu()),
            }
        return loss

    def generator_loss(self, z: torch.Tensor, x_fake: torch.Tensor) -> torch.Tensor:
        """The decoder wants its own pairs to be scored as consistent.

        Gradients flow into ``x_fake`` and therefore into the decoder; the
        discriminator's parameters are frozen for this call because the generator
        must not be able to improve its loss by degrading the critic.
        """
        for parameter in self.discriminator.parameters():
            parameter.requires_grad_(False)
        try:
            logits = self.discriminator(z, x_fake)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.ones_like(logits)
            )
        finally:
            for parameter in self.discriminator.parameters():
                parameter.requires_grad_(True)
        return loss

    def step_discriminator(self, loss: torch.Tensor) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

    # -- construction helpers -------------------------------------------------
    @staticmethod
    def flatten_x(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[0], -1)

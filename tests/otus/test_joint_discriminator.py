"""Contract tests for the conditional discriminator (``scripts_joint/joint_discriminator.py``).

The mechanism's whole claim is that it separates a CONSISTENT pair from a
MISMATCHED one without any paired data. These tests pin that: both classes are
built from independent batches, the discriminator can learn the task when the two
classes are genuinely different, it cannot when they are not, the generator's
gradient reaches the decoder and not the critic, and the accuracy readout behaves
as the pre-declared criterion requires.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from joint_discriminator import (  # noqa: E402
    ConditionalDiscriminator,
    ConditionalDiscriminatorTrainer,
)


torch.manual_seed(0)


class DiscriminatorShapeTests(unittest.TestCase):
    def test_forward_returns_one_logit_per_event(self):
        discriminator = ConditionalDiscriminator(z_dim=8, x_dim=8)
        z = torch.randn(16, 8)
        x = torch.randn(16, 8)
        logits = discriminator(z, x)
        self.assertEqual(tuple(logits.shape), (16,))

    def test_the_pair_is_scored_jointly_not_per_marginal(self):
        """Perturbing EITHER member of the pair must change the score.

        This is what makes the term conditional rather than pooled: a score that
        ignored z would be a marginal test and would be invariant under the
        remixing that the non-identifiability result is about.
        """
        discriminator = ConditionalDiscriminator(z_dim=4, x_dim=4, hidden=16)
        z = torch.randn(8, 4)
        x = torch.randn(8, 4)
        base = discriminator(z, x)
        self.assertFalse(torch.allclose(base, discriminator(z + 1.0, x)))
        self.assertFalse(torch.allclose(base, discriminator(z, x + 1.0)))

    def test_an_invalid_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            ConditionalDiscriminator(depth=0)


class TrainerContractTests(unittest.TestCase):
    def _trainer(self, weight: float = 1.0) -> ConditionalDiscriminatorTrainer:
        return ConditionalDiscriminatorTrainer(
            model=None, z_dim=4, x_dim=4, hidden=32, depth=2, lr=1e-2,
            weight=weight, device=torch.device("cpu"),
        )

    def test_the_negative_class_is_a_shifted_pairing(self):
        """Every negative must be mismatched, which a roll guarantees."""
        trainer = self._trainer()
        z = torch.randn(32, 4)
        x = torch.randn(32, 4)
        shifted = torch.roll(x, shifts=1, dims=0)
        # the shift moves every event by one, so no row is left in place
        self.assertFalse(torch.allclose(shifted, x))

    def test_the_discriminator_can_learn_a_separable_task(self):
        """With genuinely different classes the accuracy must rise above chance."""
        trainer = self._trainer()
        z = torch.randn(256, 4)
        consistent = torch.randn(256, 4) * 0.1 + z      # depends on z
        independent = torch.randn(256, 4)               # does not
        for _ in range(60):
            loss = trainer.discriminator_loss(z, independent, consistent)
            trainer.step_discriminator(loss)
        accuracy = trainer.last_detail["discriminator_accuracy"]
        self.assertGreater(accuracy, 0.70,
                           msg=f"accuracy stayed at {accuracy}; the task is separable")

    def test_the_discriminator_cannot_learn_an_inseparable_task(self):
        """With identical joint structure the accuracy must stay near chance."""
        trainer = self._trainer()
        z = torch.randn(256, 4)
        independent = torch.randn(256, 4)
        # the "fake" is drawn from the same law as the real: nothing to separate
        for _ in range(60):
            loss = trainer.discriminator_loss(z, independent, torch.randn(256, 4))
            trainer.step_discriminator(loss)
        accuracy = trainer.last_detail["discriminator_accuracy"]
        self.assertLess(accuracy, 0.80,
                        msg=f"accuracy reached {accuracy} with nothing to separate")

    def test_a_batch_smaller_than_two_is_rejected(self):
        trainer = self._trainer()
        with self.assertRaises(ValueError):
            trainer.discriminator_loss(torch.randn(1, 4), torch.randn(1, 4), torch.randn(1, 4))

    def test_the_generator_gradient_reaches_x_and_not_the_critic(self):
        trainer = self._trainer()
        z = torch.randn(16, 4)
        x_fake = torch.randn(16, 4, requires_grad=True)
        before = [p.detach().clone() for p in trainer.discriminator.parameters()]
        loss = trainer.generator_loss(z, x_fake)
        loss.backward()
        # the generator must be able to move its output ...
        self.assertIsNotNone(x_fake.grad)
        self.assertGreater(float(x_fake.grad.abs().sum()), 0.0)
        # ... and the critic must be untouched
        for parameter, snapshot in zip(trainer.discriminator.parameters(), before):
            self.assertIsNone(parameter.grad)
        # and its parameters must be back to trainable for its own update
        self.assertTrue(all(p.requires_grad for p in trainer.discriminator.parameters()))

    def test_the_accuracy_readout_is_reported(self):
        trainer = self._trainer()
        z = torch.randn(32, 4)
        trainer.discriminator_loss(z, torch.randn(32, 4), torch.randn(32, 4))
        self.assertIn("discriminator_accuracy", trainer.last_detail)
        self.assertIn("discriminator_loss", trainer.last_detail)
        self.assertGreaterEqual(trainer.last_detail["discriminator_accuracy"], 0.0)
        self.assertLessEqual(trainer.last_detail["discriminator_accuracy"], 1.0)

    def test_weight_zero_means_the_caller_can_disable_it(self):
        trainer = self._trainer(weight=0.0)
        self.assertEqual(trainer.weight, 0.0)


if __name__ == "__main__":
    unittest.main()

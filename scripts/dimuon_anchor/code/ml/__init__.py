"""ML workstream: neural response models fitted to real-data resonance anchors."""
from .neural_response import (NeuralResponse, dimuon_mass, reco_fourvec,
                              soft_core_sigma, wrap_torch)

__all__ = ["NeuralResponse", "dimuon_mass", "reco_fourvec",
           "soft_core_sigma", "wrap_torch"]

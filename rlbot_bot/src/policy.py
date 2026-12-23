"""Numpy-only forward pass for the exported actor (kept free of rlbot imports so the packager can test it)."""
from pathlib import Path

import numpy as np


class NumpyPolicy:
    """Forward pass of rlgym-learn's DiscreteFF actor: Linear+ReLU layers, softmax head."""

    def __init__(self, path: Path):
        data = np.load(path)
        n_layers = len([k for k in data.files if k.startswith("w")])
        self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(n_layers)]
        self.obs_size = self.layers[0][0].shape[1]
        self.n_actions = self.layers[-1][0].shape[0]
        self.rng = np.random.default_rng()

    def probabilities(self, obs: np.ndarray) -> np.ndarray:
        x = obs.astype(np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = np.maximum(x, 0)
        x = np.exp(x - x.max())
        return x / x.sum()

    def act(self, obs: np.ndarray, temperature: float = 0.0) -> int:
        """0 always takes the top choice, 1 samples as in training."""
        probs = self.probabilities(obs)
        if temperature > 0:
            probs = probs ** (1 / temperature)
            probs /= probs.sum()
            return int(self.rng.choice(len(probs), p=probs))
        return int(np.argmax(probs))

"""Load a trained model together with the exact encoder it was trained with.

Used by evaluate.py (in the Dojo) and by the brain node (in the Field), so both
run identical code:  raw observation dict -> encoder -> network -> action.

A trained model is always a pair of files in one folder:
    best_model.zip   the network weights (written by train.py)
    config.yaml      the settings it was trained with, including the encoder settings
"""
import os

import numpy as np
import yaml

from .training_env import build_encoder


def load_config(model_path):
    path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "config.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: keep config.yaml next to the model (train.py does this)")
    with open(path) as f:
        return yaml.safe_load(f)


class Policy:
    """policy(raw_observation_dict) -> action in [-1, 1]^2.

    ``model_path="none"`` gives a placeholder that creeps forward slowly, for testing the
    ROS plumbing before you have trained anything.
    """

    def __init__(self, model_path="none", deterministic=True):
        # deterministic=True: always take the network's best guess. During training PPO samples
        # actions around it (that is how it explores); for evaluation and deployment we do not.
        self.deterministic = deterministic
        self.camera = False
        if model_path in ("", "none", None):
            self.model, self.encoder = None, None
            return
        cfg = load_config(model_path)
        from stable_baselines3 import PPO               # imported here: the placeholder needs no torch
        self.model = PPO.load(model_path, device="cpu")
        self.encoder = build_encoder(cfg)
        self.camera = bool(cfg.get("camera", False))    # the brain only needs camera images if this is True

    def reset(self):
        """Call at the start of every episode (clears the encoder's memory, if it has any)."""
        if self.encoder is not None:
            self.encoder.reset()

    def __call__(self, raw):
        if self.model is None:
            return np.array([-0.8, 0.0], dtype=np.float32)     # 10 % speed, straight ahead
        action, _ = self.model.predict(self.encoder(raw), deterministic=self.deterministic)
        return np.asarray(action, dtype=np.float32)

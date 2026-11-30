"""Glue between the Dojo, your encoder and your reward, for training with Stable-Baselines3.

Stable-Baselines3 (SB3) expects a standard Gymnasium environment whose observations
are already vectors and whose reward is the one to maximise. The Dojo gives raw
dicts and only the official reward, so TrainingEnv wraps it:

    Dojo (raw dict, official reward) --> encoder --> vector observation
                                     --> reward  --> your shaped reward
"""
import gymnasium as gym

import rosi2d_core as r2

from .encoder import ObservationEncoder
from .reward import RewardFunction


def build_encoder(cfg):
    """An encoder from the `encoder:` section of a config (also used when loading a model)."""
    return ObservationEncoder(**cfg.get("encoder", {}))


def build_reward(cfg):
    return RewardFunction(**cfg.get("reward", {}))


class TrainingEnv(gym.Wrapper):
    """Dojo environment whose observations go through the encoder and whose reward is yours.

    The official reward is kept in info["official_reward"], in case you want to log it.
    """

    def __init__(self, env, encoder, reward_fn):
        super().__init__(env)
        self.encoder, self.reward_fn = encoder, reward_fn
        self.observation_space = encoder.observation_space

    def reset(self, **kwargs):
        raw, info = self.env.reset(**kwargs)
        self.encoder.reset()
        self.reward_fn.reset(raw, info)
        return self.encoder(raw), info

    def step(self, action):
        raw, official, terminated, truncated, info = self.env.step(action)
        info["official_reward"] = official
        reward = self.reward_fn(raw, official, terminated, truncated, info)
        return self.encoder(raw), reward, terminated, truncated, info


def make_env(cfg, train=True):
    """A function that creates one training (or evaluation) environment from a config dict.

    SB3 calls it once per parallel environment (`n_envs` in the config).
    """
    seeds = tuple(cfg["train_seeds"] if train else cfg["eval_seeds"])

    def _make():
        env = r2.make(cfg["level"], conditions=cfg.get("conditions", "dojo"), map_set=cfg.get("map_set", "public"),
                      seeds=seeds, camera=cfg.get("camera", False))
        return TrainingEnv(env, build_encoder(cfg), build_reward(cfg))
    return _make

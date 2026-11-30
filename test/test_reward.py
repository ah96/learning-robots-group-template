"""Starter tests for the reward. Add your own: your tests are graded by whether they catch bugs (Proposal, tag `proposal`)."""
import numpy as np

from rosi_rescue.learning.reward import RewardFunction


def raw_obs(x):
    return {"scan": np.full(221, 3.0, np.float32), "odom": np.array([x, 0, 0, 0, 0], np.float32),
            "goal": np.array([2.0, 0.0], np.float32)}


def info(outcome=None, events=()):
    return {"events": list(events), "outcome": outcome}


def test_moving_towards_the_goal_is_rewarded():
    r = RewardFunction()
    r.reset(raw_obs(0.0), info())
    assert r(raw_obs(0.1), 0.0, False, False, info()) > 0


def test_collision_is_punished():
    r = RewardFunction()
    r.reset(raw_obs(0.0), info())
    assert r(raw_obs(0.0), -1.0, True, False, info("COLLIDED")) < 0

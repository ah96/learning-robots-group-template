"""ROSI's motivation: the reward used for training.

What is a reward?
    After every step (0.1 s), the environment tells the learner one number: how
    good was that? PPO changes the policy so that actions which led to more
    (discounted) reward become more likely. ROSI will maximise *exactly* what
    you write here, including your mistakes ("reward hacking").

The Dojo itself only reports the official outcome (+1 success, -1 collision,
small amounts per waypoint or survivor). That is too rare to learn from
quickly, so we add *shaping*: small, frequent rewards that point in the
right direction.

The reward exists only in training. Your brain in the Field never sees it.

This starter reward is deliberately simple:
    + progress     getting closer to the goal, in a straight line          (L1, L2)
    + event        reaching a waypoint (L2) or finding a survivor (L3)
    + success      reaching the goal / getting back home
    - collision    crashing
    - step         a small time cost, so ROSI does not dawdle

Known weak points, to fix and measure (one change at a time!):
    TODO: straight-line progress leads into dead ends in a maze. The Dojo offers
          info["geodesic_dist"], the shortest path through the building (training only).
    TODO: penalise driving close to walls (min of raw["scan"]); ROSI needs about 1 m to brake from full speed
    TODO: penalise spinning in place / wobbling
    TODO: L3 has no progress term at all here: reward a rising beacon signal, or progress
          toward the nearest survivor / home via info["geodesic_dist"]
"""
from .encoder import goal_in_robot_frame


class RewardFunction:
    """The constructor arguments come from the `reward:` section of your config file."""

    def __init__(self, progress=1.0, success=10.0, collision=-10.0, step=-0.01, event=3.0):
        self.progress, self.success, self.collision, self.step, self.event = progress, success, collision, step, event
        self.prev_dist = None

    def reset(self, raw, info):
        """Called after every env.reset()."""
        self.prev_dist = goal_in_robot_frame(raw)[0]

    def __call__(self, raw, official_reward, terminated, truncated, info):
        """Reward for the step that just happened. `info["events"]` lists what happened in it."""
        dist = goal_in_robot_frame(raw)[0]
        events = info["events"]
        reward = self.step
        if "waypoint_reached" in events or "survivor_found" in events:
            reward += self.event                        # the goal jumped to the next waypoint: no progress term now
        elif raw["goal"].any():                         # L1/L2 (L3 has no goal: goal is all zeros)
            reward += self.progress * (self.prev_dist - dist)
        self.prev_dist = dist
        if info["outcome"] == "SUCCEEDED":
            reward += self.success
        elif info["outcome"] == "COLLIDED":
            reward += self.collision
        return float(reward)

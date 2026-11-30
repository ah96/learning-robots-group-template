"""ROSI's senses: turn the raw observation dict into the vector the neural network sees.

Why an encoder at all?
    Neural networks learn much faster from a small vector of numbers in [-1, 1]
    than from 221 raw laser ranges that contain `inf`. The encoder decides what
    ROSI "pays attention to" and in which form. It is one of the two places
    (with reward.py) where your design decisions matter most.

The SAME encoder runs in training (Dojo) and in your brain node (Field):
`policy.py` loads it from the config.yaml saved next to every model.

The raw observation dict (see rosi2d_core.RosiEnv for details):
    scan          (221,)       laser ranges in metres, -110 deg (right) ... +110 deg (left); inf = nothing seen
    odom          (5,)         x, y, yaw, v, w in the odom frame (where ROSI started)
    goal          (2,)         goal / current waypoint x, y in the odom frame (zeros in L3)
    beacon        (3,)         survivor signal strengths in dBm (-100 = found or too weak), L3
    found         (3,)         1 for survivors already found, L3
    time_left     (1,)         seconds
    camera_rgb    (60, 80, 3)  head camera image, only if `camera: true` in the config
    camera_depth  (60, 80)     head camera depth in metres (0 = no reading), only with the camera

This starter encoder is deliberately simple. It works for L1 and gives L3 a first
set of beacon features. Ideas to try (each one is a small, testable change; measure it!):
    TODO: more or fewer laser sectors; min- vs. mean-pooling; log-scaled ranges
    TODO: add the previous action (helps against wobbling)
    TODO: stack the last k observations (motion, and memory for L3)
    TODO: L3: use the camera, e.g. `survivor_in_image()` below, to tell where a survivor is
    TODO: L3: a "way home" feature (home is the origin of the odom frame)
"""
import gymnasium as gym
import numpy as np

from rosi2d_core import N_BEAMS, V_MAX, W_MAX

LASER_CAP = 5.0                 # m; farther than this does not matter much for driving, so we cap it


# ------------------------------------------------------------------ helper functions (reuse them in your own encoder)

def goal_in_robot_frame(raw):
    """Distance (m) and bearing (rad, + = to the left) of the current goal, as seen from ROSI."""
    x, y, yaw = raw["odom"][:3]
    dx, dy = raw["goal"][0] - x, raw["goal"][1] - y
    bearing = np.arctan2(dy, dx) - yaw
    return float(np.hypot(dx, dy)), float(np.arctan2(np.sin(bearing), np.cos(bearing)))


def scan_sectors(scan, n_sectors, cap=LASER_CAP):
    """Split the 221 beams into n_sectors groups (right to left) and keep the closest range of each.

    Taking the minimum (not the mean) is the safe choice: one close wall in a sector is what matters.
    """
    s = np.nan_to_num(np.asarray(scan, dtype=np.float32), nan=cap, posinf=cap)
    s = np.clip(s, 0.0, cap)
    return np.array([part.min() for part in np.array_split(s, n_sectors)], dtype=np.float32)


def survivor_in_image(rgb):
    """Where is an (unfound, orange) survivor in the camera image?

    Returns (visible, horizontal position in [-1, 1] with -1 = left edge, share of the image it covers).
    A simple colour threshold, no deep learning needed. Not used by the starter encoder (TODO above).
    """
    r, g, b = (rgb[..., k].astype(np.int16) for k in range(3))
    mask = (r > 150) & (r - g > 60) & (g - b > 20)                 # orange-ish pixels
    if not mask.any():
        return 0.0, 0.0, 0.0
    cols = np.nonzero(mask)[1]
    return 1.0, float(cols.mean() / (rgb.shape[1] - 1) * 2.0 - 1.0), float(mask.mean())


# ------------------------------------------------------------------ the encoder

class ObservationEncoder:
    """Raw observation dict -> float32 vector in [-1, 1].

    The constructor arguments come from the `encoder:` section of your config file.
    """

    def __init__(self, n_sectors=24, goal_scale=10.0, beacons=False):
        self.n_sectors, self.goal_scale, self.beacons = n_sectors, goal_scale, beacons
        size = n_sectors + 5 + (6 if beacons else 0)
        # Stable-Baselines3 reads the input size from here:
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (size,), np.float32)

    def reset(self):
        """Called at the start of every episode. Clear any memory here (once your encoder has some)."""

    def __call__(self, raw):
        assert len(raw["scan"]) == N_BEAMS
        parts = []
        # 1. laser: closest obstacle per sector, scaled to [-1, 1] (-1 = touching, +1 = far away)
        parts.append(scan_sectors(raw["scan"], self.n_sectors) / LASER_CAP * 2.0 - 1.0)
        # 2. goal: how far and in which direction (cos/sin avoid the jump between -pi and +pi)
        dist, bearing = goal_in_robot_frame(raw)
        parts.append([min(dist / self.goal_scale, 1.0) * 2.0 - 1.0, np.cos(bearing), np.sin(bearing)])
        # 3. own motion, from odometry
        parts.append([raw["odom"][3] / V_MAX * 2.0 - 1.0, raw["odom"][4] / W_MAX])
        # 4. L3 only: survivor signal strengths (-100 dBm -> -1, -40 dBm -> +1) and found flags
        if self.beacons:
            parts.append((np.asarray(raw["beacon"]) + 100.0) / 60.0 * 2.0 - 1.0)
            parts.append(np.asarray(raw["found"]) * 2.0 - 1.0)
        return np.clip(np.concatenate([np.ravel(p) for p in parts]), -1.0, 1.0).astype(np.float32)


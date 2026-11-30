"""Starter tests for the encoder. Add your own: your tests are graded by whether they catch bugs (Proposal, tag `proposal`).

Good tests pin down behaviour a bug would break: signs (left/right), order (sectors), ranges ([-1, 1]),
special values (inf, nan), and what happens at the edges.
"""
import numpy as np

from rosi2d_core import N_BEAMS
from rosi_rescue.learning.encoder import ObservationEncoder, goal_in_robot_frame, scan_sectors, survivor_in_image


def raw_obs(scan=3.0, goal=(1.0, 0.0), odom=(0, 0, 0, 0, 0)):
    return {"scan": np.full(N_BEAMS, scan, np.float32), "odom": np.array(odom, np.float32),
            "goal": np.array(goal, np.float32), "beacon": np.full(3, -100.0, np.float32),
            "found": np.zeros(3, np.float32), "time_left": np.array([60.0], np.float32)}


def test_output_shape_and_range():
    enc = ObservationEncoder()
    x = enc(raw_obs(scan=np.inf))
    assert x.shape == enc.observation_space.shape
    assert np.all(x >= -1) and np.all(x <= 1)


def test_goal_to_the_left_has_positive_bearing():
    dist, bearing = goal_in_robot_frame(raw_obs(goal=(0.0, 2.0)))
    assert dist == 2.0 and bearing > 0


def test_sectors_run_from_right_to_left():
    scan = np.full(N_BEAMS, 5.0)
    scan[0] = 0.5                                       # beam 0 = -110 deg = far right
    s = scan_sectors(scan, 22)
    assert s[0] == 0.5 and s[-1] == 5.0


def test_survivor_detector_finds_orange_on_the_left():
    rgb = np.full((60, 80, 3), 120, np.uint8)
    rgb[30:40, 5:15] = (235, 110, 30)
    visible, x, share = survivor_in_image(rgb)
    assert visible == 1.0 and x < -0.5 and share > 0

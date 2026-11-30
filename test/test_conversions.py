"""Tests for ROS message -> observation conversions (need a sourced ROS 2 installation)."""
import math

import numpy as np
import pytest

sensor_msgs = pytest.importorskip("sensor_msgs.msg")

from rosi2d_core import BEAM_ANGLES, N_BEAMS                                    # noqa: E402
from rosi_rescue.ros.conversions import image_to_depth, image_to_rgb, scan_to_ranges   # noqa: E402


def laser(ranges, angle_min, increment):
    m = sensor_msgs.LaserScan()
    m.angle_min, m.angle_increment = float(angle_min), float(increment)
    m.angle_max = float(angle_min + increment * (len(ranges) - 1))
    m.range_min, m.range_max = 0.05, 10.0
    m.ranges = [float(r) for r in ranges]
    return m


def test_simulator_scan_passes_through():
    r = np.linspace(1, 5, N_BEAMS)
    out = scan_to_ranges(laser(r, BEAM_ANGLES[0], BEAM_ANGLES[1] - BEAM_ANGLES[0]))
    assert out.shape == (N_BEAMS,) and np.allclose(out, r)


def test_finer_real_laser_is_resampled():
    inc = math.radians(1 / 3)                           # the real TiM571: 0.33 deg
    n = int(round(math.radians(220) / inc)) + 1
    r = np.full(n, 4.0)
    r[n // 2] = 1.0                                     # one close return straight ahead
    out = scan_to_ranges(laser(r, -math.radians(110), inc))
    assert out.shape == (N_BEAMS,) and out[N_BEAMS // 2] == 1.0 and out[0] == 4.0


def test_invalid_returns_become_inf():
    r = np.full(N_BEAMS, 2.0)
    r[3], r[4] = float("nan"), 0.0
    out = scan_to_ranges(laser(r, BEAM_ANGLES[0], BEAM_ANGLES[1] - BEAM_ANGLES[0]))
    assert np.isinf(out[3]) and np.isinf(out[4])


def test_images_are_converted_and_resized():
    img = sensor_msgs.Image()
    img.height, img.width, img.encoding, img.step = 480, 640, "bgr8", 640 * 3
    data = np.zeros((480, 640, 3), np.uint8)
    data[..., 0] = 200                                  # blue in BGR
    img.data = data.tobytes()
    rgb = image_to_rgb(img)
    assert rgb.shape == (60, 80, 3) and rgb[0, 0, 2] == 200 and rgb[0, 0, 0] == 0
    dep = sensor_msgs.Image()
    dep.height, dep.width, dep.encoding, dep.step = 60, 80, "32FC1", 80 * 4
    d = np.full((60, 80), np.nan, np.float32)
    d[10, 10] = 2.5
    dep.data = d.tobytes()
    out = image_to_depth(dep)
    assert out[10, 10] == 2.5 and out[0, 0] == 0.0

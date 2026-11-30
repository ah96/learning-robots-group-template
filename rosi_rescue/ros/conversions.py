"""ROS messages -> the raw observation dict the Dojo produces.

These are plain functions, so you can unit-test them without starting any node.
They are the bridge between the Field and everything you trained: if a
conversion is wrong here, your policy sees nonsense in the Field even though
it worked in the Dojo. That is a common "sim-to-real" bug.

The functions also accept sensors that differ from the simulator (the real
TIAGo's laser has 0.33 deg resolution, its camera 640 x 480 pixels): they are
resampled to the layout the Dojo uses, so a trained policy still fits.
"""
import math

import numpy as np

from rosi2d_core import BEAM_ANGLES, CAMERA_HEIGHT, CAMERA_WIDTH, N_BEAMS

_BEAM_STEP = float(BEAM_ANGLES[1] - BEAM_ANGLES[0])


def yaw_from_quaternion(q):
    """Heading (rad) from a geometry_msgs/Quaternion, for a robot driving on flat ground."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def scan_to_ranges(msg):
    """sensor_msgs/LaserScan -> (221,) ranges in metres at rosi2d_core.BEAM_ANGLES; inf = nothing seen."""
    r = np.asarray(msg.ranges, dtype=np.float32)
    r = np.where(np.isfinite(r) & (r >= msg.range_min) & (r <= msg.range_max), r, np.inf).astype(np.float32)
    if r.size == N_BEAMS and abs(msg.angle_min - BEAM_ANGLES[0]) < 1e-4 and abs(msg.angle_increment - _BEAM_STEP) < 1e-6:
        return r                                        # the simulator's layout: nothing to do
    # another laser: each simulated beam takes the closest return within +-half a beam step
    angles = msg.angle_min + np.arange(r.size) * msg.angle_increment
    out = np.full(N_BEAMS, np.inf, dtype=np.float32)
    k = np.round((angles - BEAM_ANGLES[0]) / _BEAM_STEP).astype(int)
    ok = (k >= 0) & (k < N_BEAMS)
    np.minimum.at(out, k[ok], r[ok])
    return out


def odom_to_array(msg):
    """nav_msgs/Odometry -> (x, y, yaw, v, w) in the odom frame."""
    p, t = msg.pose.pose, msg.twist.twist
    return np.array([p.position.x, p.position.y, yaw_from_quaternion(p.orientation), t.linear.x, t.angular.z],
                    dtype=np.float32)


def goal_to_array(msg):
    """geometry_msgs/PoseStamped (odom frame) -> (x, y)."""
    return np.array([msg.pose.position.x, msg.pose.position.y], dtype=np.float32)


def beacon_to_arrays(msg):
    """rosi2d_interfaces/Beacon -> (rssi (3,), found (3,))."""
    rssi = np.full(3, -100.0, dtype=np.float32)
    found = np.zeros(3, dtype=np.float32)
    rssi[:len(msg.rssi)] = msg.rssi[:3]
    found[:len(msg.found)] = msg.found[:3]
    return rssi, found


def _resize_nearest(img, height=CAMERA_HEIGHT, width=CAMERA_WIDTH):
    if img.shape[0] == height and img.shape[1] == width:
        return img
    rows = (np.arange(height) + 0.5) * img.shape[0] / height
    cols = (np.arange(width) + 0.5) * img.shape[1] / width
    return img[rows.astype(int)][:, cols.astype(int)]


def image_to_rgb(msg):
    """sensor_msgs/Image (rgb8 or bgr8) -> (60, 80, 3) uint8, like the Dojo's camera_rgb."""
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError(f"unsupported colour encoding {msg.encoding!r}")
    img = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    img = img.reshape(msg.height, msg.width, 3)
    if msg.encoding == "bgr8":
        img = img[..., ::-1]
    return np.ascontiguousarray(_resize_nearest(img))


def image_to_depth(msg):
    """sensor_msgs/Image (32FC1 in metres, or 16UC1 in millimetres) -> (60, 80) float32 metres, 0 = no reading."""
    if msg.encoding == "32FC1":
        d = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
    elif msg.encoding == "16UC1":
        d = np.frombuffer(bytes(msg.data), dtype=np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
        d = d.astype(np.float32) / 1000.0
    else:
        raise ValueError(f"unsupported depth encoding {msg.encoding!r}")
    return np.nan_to_num(_resize_nearest(d), nan=0.0, posinf=0.0).astype(np.float32)

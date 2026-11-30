"""ROSI's brain in the Field: ROS messages -> raw observation -> policy -> velocity command.

    ros2 launch rosi_rescue brain.launch.py model:=models/L1/best_model.zip

How it works:
    * Subscriptions keep the newest message of every sensor (laser, odometry, goal,
      mission status, beacons, camera) as numpy arrays in `self.raw`, the same dict
      the Dojo gives you in training (see conversions.py).
    * A timer runs at 10 Hz on *sim time* (use_sim_time is set in the launch file),
      exactly the Dojo's 0.1 s step. Each tick: policy(raw) -> action -> Twist.
    * When an episode ends or a new one starts (/mission/status), ROSI stops and
      the policy's memory is cleared.

Only the topics listed as allowed in the Project Description may be used.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSPresetProfiles, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, LaserScan

from rosi2d_core import TOPICS, action_to_twist
from rosi2d_interfaces.msg import Beacon, MissionStatus

from ..learning.policy import Policy
from . import conversions as conv

try:
    from rclpy.executors import ExternalShutdownException
except ImportError:                                     # rclpy versions without it
    ExternalShutdownException = KeyboardInterrupt

SENSOR_DATA = QoSPresetProfiles.SENSOR_DATA.value     # laser, camera, beacon: best effort, like real sensors
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Brain(Node):
    def __init__(self):
        super().__init__("rosi_brain")                  # the grader looks for exactly this name
        model = self.declare_parameter("model", "none").value
        deterministic = self.declare_parameter("deterministic", True).value
        self.policy = Policy(model, deterministic=deterministic)
        self.get_logger().info(f"loaded policy from '{model}' (camera: {self.policy.camera})")

        # the newest value of every input, in the Dojo's format
        self.raw = {"scan": None, "odom": None, "goal": np.zeros(2, np.float32),
                    "beacon": np.full(3, -100.0, np.float32), "found": np.zeros(3, np.float32),
                    "time_left": np.zeros(1, np.float32)}
        if self.policy.camera:
            self.raw["camera_rgb"], self.raw["camera_depth"] = None, None
        self.running, self.episode = False, None

        self.create_subscription(LaserScan, TOPICS["scan"], self.on_scan, SENSOR_DATA)
        self.create_subscription(Odometry, TOPICS["odom"], self.on_odom, 10)
        self.create_subscription(PoseStamped, "/mission/goal", self.on_goal, LATCHED)
        self.create_subscription(MissionStatus, "/mission/status", self.on_status, LATCHED)
        self.create_subscription(Beacon, "/rosi/beacon", self.on_beacon, SENSOR_DATA)
        if self.policy.camera:                          # images cost CPU: subscribe only if the policy uses them
            self.create_subscription(Image, TOPICS["camera_rgb"], self.on_rgb, SENSOR_DATA)
            self.create_subscription(Image, TOPICS["camera_depth"], self.on_depth, SENSOR_DATA)
        self.cmd_pub = self.create_publisher(Twist, TOPICS["cmd_vel"], 10)
        self.create_timer(0.1, self.tick)               # 10 Hz on sim time

    # ------------------------------------------------------------------ inputs: keep the newest message
    def on_scan(self, msg):
        self.raw["scan"] = conv.scan_to_ranges(msg)

    def on_odom(self, msg):
        self.raw["odom"] = conv.odom_to_array(msg)

    def on_goal(self, msg):
        self.raw["goal"] = conv.goal_to_array(msg)

    def on_beacon(self, msg):
        self.raw["beacon"], self.raw["found"] = conv.beacon_to_arrays(msg)

    def on_rgb(self, msg):
        self.raw["camera_rgb"] = conv.image_to_rgb(msg)

    def on_depth(self, msg):
        self.raw["camera_depth"] = conv.image_to_depth(msg)

    def on_status(self, msg):
        self.raw["time_left"] = np.array([msg.time_left], dtype=np.float32)
        running = msg.state == MissionStatus.RUNNING
        if running and (msg.episode != self.episode or not self.running):
            self.episode = msg.episode                  # a new episode started: clear any policy memory
            self.policy.reset()
        self.running = running

    # ------------------------------------------------------------------ control loop
    def tick(self):
        cmd = Twist()                                   # all zeros = stop
        ready = self.running and all(v is not None for v in self.raw.values())
        # TODO (mid-term, readiness check): never act on stale data. If the newest laser scan is older
        # than ~0.3 s of sim time, publish zero velocity instead. Hint: remember
        # self.get_clock().now() in on_scan and compare it here.
        if ready:
            v, w = action_to_twist(self.policy(self.raw))
            cmd.linear.x, cmd.angular.z = v, w
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = Brain()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.cmd_pub.publish(Twist())               # leave ROSI standing still
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

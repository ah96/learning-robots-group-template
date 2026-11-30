"""ROSI's brain for the Field.

    ros2 launch rosi_rescue brain.launch.py model:=models/L1/best_model.zip
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("model", default_value="none",
                              description="path to a trained model .zip (config.yaml must be next to it)"),
        Node(package="rosi_rescue", executable="rosi_brain", name="rosi_brain", output="screen",
             parameters=[{"model": ParameterValue(LaunchConfiguration("model"), value_type=str),
                          "use_sim_time": True}]),
    ])

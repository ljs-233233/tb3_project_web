"""Gazebo empty world with a TurtleBot3 Burger, window optional (laptop only).

    ros2 launch tb3_tracking sim_world.launch.py            # with Gazebo window
    ros2 launch tb3_tracking sim_world.launch.py gui:=false # headless (faster)

Then, in another terminal:
    ros2 run tb3_tracking track --ros-args -p use_sim_time:=true -p trajectory:=figure8_000
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    tb3 = get_package_share_directory("turtlebot3_gazebo")
    gz = get_package_share_directory("gazebo_ros")
    world = os.path.join(tb3, "worlds", "empty_world.world")

    def include(pkg_dir, name, **args):
        return IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(pkg_dir, "launch", name)),
            launch_arguments=args.items())

    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true"),
        SetEnvironmentVariable("TURTLEBOT3_MODEL", "burger"),
        include(gz, "gzserver.launch.py", world=world),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(gz, "launch", "gzclient.launch.py")),
            condition=IfCondition(LaunchConfiguration("gui"))),
        include(tb3, "robot_state_publisher.launch.py", use_sim_time="true"),
        include(tb3, "spawn_turtlebot3.launch.py", x_pose="0.0", y_pose="0.0"),
    ])

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource

HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("nav2_bringup"), "launch", "navigation_launch.py")),
        launch_arguments={
            "use_sim_time": "true",
            "autostart": "true",
            "params_file": os.path.join(HERE, "nav2_params.yaml"),
            "use_composition": "False",
        }.items(),
    )
    return LaunchDescription([
        SetEnvironmentVariable("RCUTILS_LOGGING_BUFFERED_STREAM", "0"),
        SetEnvironmentVariable("PYTHONUNBUFFERED", "1"),
        ExecuteProcess(cmd=["python3", os.path.join(HERE, "t5_odom_node.py")], output="screen"),
        ExecuteProcess(cmd=["python3", os.path.join(HERE, "aruco_node.py")], output="screen",
                       respawn=True, respawn_delay=2.0),
        TimerAction(period=3.0, actions=[nav2]),
    ])

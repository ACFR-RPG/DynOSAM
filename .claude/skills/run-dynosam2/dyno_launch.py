#!/usr/bin/env python3
"""Run a DynoSAM launch file with launch arguments AND extra GFlags.

`ros2 launch` cannot forward GFlags to the node, so this includes the launch
file in a LaunchService whose argv carries the GFlags (DynosamNode appends
non-ROS argv to the node command line, after the .flags files, so they win).

Runs inside the dev container. Usage:
  dyno_launch.py PACKAGE LAUNCH_FILE [name:=value ...] [-- --gflag=value ...]
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchService
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2

    # Split launch arguments (name:=value) from pass-through GFlags (after --)
    if "--" in argv:
        split = argv.index("--")
        launch_part, gflags = argv[:split], argv[split + 1:]
    else:
        launch_part, gflags = argv, []
    package, launch_file, *launch_args = launch_part

    launch_arguments = {}
    for arg in launch_args:
        key, sep, value = arg.partition(":=")
        if not sep:
            raise ValueError(f"Launch argument must be name:=value, got '{arg}'")
        launch_arguments[key] = value

    launch_file_path = os.path.join(
        get_package_share_directory(package), "launch", launch_file)
    include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([launch_file_path]),
        launch_arguments=launch_arguments.items())

    service = LaunchService(argv=gflags)
    service.include_launch_description(LaunchDescription([include]))
    return service.run()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

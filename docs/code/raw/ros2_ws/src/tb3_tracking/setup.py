from glob import glob

from setuptools import setup

package_name = "tb3_tracking"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Xueheng Zhou",
    description="Trajectory tracking on a TurtleBot3 (Gazebo or real robot).",
    license="MIT",
    entry_points={
        "console_scripts": [
            "track = tb3_tracking.track:main",
            "tag_tools = tb3_tracking.tag_tools:main",
            "live_plot = tb3_tracking.live_plot:main",
            "plot_run = tb3_tracking.plot_run:main",
        ],
    },
)

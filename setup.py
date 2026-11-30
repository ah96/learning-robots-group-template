from glob import glob

from setuptools import find_packages, setup

package_name = "rosi_rescue"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Group N",
    maintainer_email="you@example.org",
    description="ROSI: Flatland Rescue - our group's learned brain",
    license="Apache-2.0",
    entry_points={"console_scripts": [
        "rosi_brain = rosi_rescue.ros.brain_node:main",
        "train = rosi_rescue.learning.train:main",
        "evaluate = rosi_rescue.learning.evaluate:main",
    ]},
)

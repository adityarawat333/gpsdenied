from setuptools import setup

package_name = "drone_controller"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    install_requires=[
        "setuptools",
        "numpy",
    ],
    zip_safe=True,
    maintainer="Aditya",
    maintainer_email="your_email@example.com",
    description=(
        "Research-grade GNSS-denied autonomous drone "
        "controller using RL + Tilt-Prioritized Control + PX4 + ROS2"
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            # Main controller node
            "controller_node = "
            "drone_controller.controller_node:main",

            # RL inference node
            "rl_node = "
            "drone_controller.rl_node:main",
        ],
    },
)
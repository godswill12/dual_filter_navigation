from setuptools import find_packages, setup

package_name = 'kalman_filter_turtlebot'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'kalman_filter = kalman_filter_turtlebot.kalman_filter:main',
            'simple_controller = kalman_filter_turtlebot.simple_controller:main',
            'ground_truth_odom_publisher = kalman_filter_turtlebot.ground_truth_odom_publisher:main',
            'kalman_error_checker = kalman_filter_turtlebot.kalman_error_checker:main',
            'ekf_with_control = kalman_filter_turtlebot.ekf_with_control:main',
            'random_controller = kalman_filter_turtlebot.random_controller:main',
            'initial_pose_publisher = kalman_filter_turtlebot.initial_pose_publisher:main',
            'send_nav2_goal = kalman_filter_turtlebot.send_nav2_goal:main',
            'localization_comparator = kalman_filter_turtlebot.ekf_vs_amcl:main',
            

        ],
    },
)

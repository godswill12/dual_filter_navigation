# Dual Filter Navigation ROS2 Package

## Overview
This ROS2 node implements a dual-filter navigation system combining:
- Extended Kalman Filter (EKF)
- Extended Information Filter (EIF)

The system fuses data from multiple sensors (odometry, IMU, and AMCL localization) to estimate a robot's pose and navigate to a predefined goal position. It includes visualization capabilities and performance comparison between the two filtering approaches.

## Features

- **Multi-sensor fusion**: Combines wheel odometry, IMU, and map-based localization (AMCL)
- **Dual filtering**: Simultaneously runs EKF and EIF for state estimation
- **Visualization**:
  - Live trajectory plotting (raw odometry vs filtered estimates)
  - RViz-compatible path messages
  - Goal marker visualization
- **Navigation**: Simple proportional controller for goal-reaching behavior
- **Performance analysis**: Saves trajectory and error comparison plots on shutdown

## Requirements

- ROS2 Humble or newer
- Python 3.8+
- Required Python packages:
  - numpy
  - matplotlib
  - rclpy
  - nav_msgs
  - sensor_msgs
  - geometry_msgs
  - visualization_msgs

## Topics

### Subscriptions
- `/odom` - Wheel odometry input
- `/imu` - IMU data
- `/cmd_vel` - Commanded velocity (for prediction)
- `/amcl_pose` - AMCL localization pose

### Publications
- `/odometry/filtered` - EKF-filtered odometry
- `/odometry/eif` - EIF-filtered odometry
- `/cmd_vel` - Navigation commands
- `/goal_marker` - Visualization marker for goal position
- `/path/raw` - Path from raw odometry
- `/path/ekf` - Path from EKF estimates
- `/path/eif` - Path from EIF estimates

## Parameters
- `use_sim_time` (bool, default: True) - Whether to use simulated time

## Usage

1. Launch the node:
```bash
ros2 run your_package_name dual_filter_navigation
```

2. The node will:
- Begin fusing sensor data using both EKF and EIF
- Publish filtered odometry estimates
- Navigate toward the predefined goal (default: [2.0, 3.0])
- Visualize trajectories in RViz and live matplotlib plots

3. On shutdown (Ctrl+C), the node will:
- Save trajectory comparison plot as `filter_trajectory_comparison.png`
- Save error comparison plot as `filter_error_comparison.png`

## Customization

To modify the goal position, edit the `self.goal` initialization in the `__init__` method:
```python
self.goal = np.array([x_position, y_position])  # Replace with your desired coordinates
```

## Performance Tuning

The filter performance can be adjusted by modifying:
- Process noise covariance matrix (`self.Q`)
- Measurement noise matrices (`self.R_odom`, `self.R_imu`, `self.R_map`)
- Control gains in the `control_loop` method

## Visualization

The node provides several visualization options:
1. **Live matplotlib plot**: Shows real-time comparison of raw odometry vs filtered trajectories
2. **RViz paths**: Publish Path messages for visualization in RViz
3. **Goal marker**: Displays a red sphere at the target position

## Notes

- The node adds artificial noise to raw odometry data to better demonstrate the filtering performance
- Both filters share the same motion model and measurement models for fair comparison
- The EIF implementation includes safeguards against matrix inversion failures
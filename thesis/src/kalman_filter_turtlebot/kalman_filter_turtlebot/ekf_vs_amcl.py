#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TwistStamped, PoseStamped, Quaternion, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA
from builtin_interfaces.msg import Duration
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from tf2_ros import Buffer, TransformListener
import csv
from geometry_msgs.msg import TransformStamped
import tf2_geometry_msgs
import time
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class DualFilterNavigation(Node):
    def __init__(self):
        super().__init__('dual_filter_navigation')

        # If using simulated time, declare parameter:
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)

        # ── EKF state and covariance (5×1 state, 5×5 covariance) ──
        # State vector: [x, y, θ, v, ω]
        self.ekf_state = np.zeros(5)
        self.ekf_covariance = np.eye(5) * 0.1

        # EIF state—unchanged, we focus on EKF here
        self.eif_information_state = np.zeros(5)
        self.eif_information_matrix = np.eye(5) * 0.1

        # Process noise Q (5×5) and measurement noise R_odom, R_imu, R_map
        self.Q = np.diag([0.1, 0.1, 0.05, 0.01, 0.01])
        self.R_odom = np.diag([0.1, 0.1, 0.05])   # for odometry updates
        self.R_imu = np.diag([0.05, 0.05, 0.01])  # for IMU updates
        # We'll extract R_map from the AMCL message's covariance if possible.
        # Otherwise, define a default:
        self.R_map = np.diag([0.2, 0.2, 0.1])

        # Goal position (merged from both codes)
        self.goal = np.array([1.5, 1.5])  # Using values from code 1 as default
        self.ground_truth_pose = None
        self.amcl_pose = None

        self.goal_reached = False
        self.nav2_path_sub = self.create_subscription(
            Path, '/plan', self.nav2_path_callback, 10)
        self.nav2_path_positions = []
        # Complete history of all waypoints ever removed from the path
        self.nav2_full_path_history = []
        # Previous path for comparison
        self.prev_nav2_path_positions = []
        self.eif_velocities_with_time = []

        # ── Subscriptions ──
        # 1) Wheel odometry
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)
        # 2) IMU
        self.imu_sub = self.create_subscription(
            Imu, '/imu', self.imu_callback, 10)
        # 3) Commanded velocity (for prediction)
        self.cmd_vel_sub = self.create_subscription(
            TwistStamped, '/cmd_vel', self.cmd_vel_callback, 10)
        # 4) Map‐based pose (AMCL)
        self.amcl_sub = self.create_subscription(
            Odometry, '/amcl_pose', self.amcl_callback, 10)
        # 5) Ground truth pose (for comparison)
        self.ground_truth_sub = self.create_subscription(
            Odometry, '/ground_truth_pose', self.ground_truth_callback, 10)

        # ── Publishers ──
        self.cmd_vel_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.filtered_odom_pub = self.create_publisher(Odometry, '/odometry/filtered', 10)
        self.eif_odom_pub = self.create_publisher(Odometry, '/odometry/eif', 10)
        self.marker_pub = self.create_publisher(Marker, '/goal_marker', 1)
        self.comparison_marker_pub = self.create_publisher(MarkerArray, '/comparison_markers', 10)
        self.path_raw_pub = self.create_publisher(Path, '/path/raw', 10)
        self.path_ekf_pub = self.create_publisher(Path, '/path/ekf', 10)
        self.path_eif_pub = self.create_publisher(Path, '/path/eif', 10)
        self.path_amcl_pub = self.create_publisher(Path, '/path/amcl', 10)
        self.path_gt_pub = self.create_publisher(Path, '/path/ground_truth', 10)

        # ── Paths for visualization ──
        self.raw_path = Path()
        self.raw_path.header.frame_id = 'odom'
        self.ekf_path = Path()
        self.ekf_path.header.frame_id = 'odom'
        self.eif_path = Path()
        self.eif_path.header.frame_id = 'odom'
        self.amcl_path = Path()
        self.amcl_path.header.frame_id = 'map'
        self.gt_path = Path()
        self.gt_path.header.frame_id = 'map'

        # For plotting

        self.raw_positions = []       # For noisy odometry positions
        self.ekf_positions = []       # For EKF filtered positions
        self.eif_positions = []       # For EIF filtered positions
        self.amcl_positions = []      # For AMCL positions
        self.gt_positions = []        # For ground truth positions
        
        # Nav2 command tracking
        self.nav2_cmd_vel_times = []      # Timestamps of velocity commands
        self.nav2_cmd_vel_linear = []     # Linear velocity commands
        self.nav2_cmd_vel_angular = []    # Angular velocity commands
        self.nav2_path_received = False   # Flag for path reception

        self.nav2_path_positions_with_time = []  # Stores tuples of (timestamp, x, y)
        self.nav2_full_path_history_with_time = []  # Complete history with timestamps

        self.ekf_positions_with_time = []
        self.ekf_velocities_with_time = []  # (timestamp, linear_v, angular_v)
        self.raw_velocities_with_time = []  # For comparison



        self.planned_velocities_with_time = []
        self.eif_positions_with_time = []


        
        # For control & prediction
        self.last_cmd_vel = TwistStamped()
        self.last_time = self.get_clock().now()

        # ── Action client for Nav2 goal sending ──
        self.nav2_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.goal_sent = False

        self.create_timer(0.1, self.predict)            # 10 Hz predict()
        self.create_timer(0.2, self.publish_goal_marker)  # 5 Hz goal marker
        # Remove the custom control loop - Nav2 will handle control
        # self.create_timer(0.1, self.control_loop)     # DELETE THIS LINE
        self.create_timer(0.5, self.send_nav2_goal)     # 2 Hz goal sending check
        self.create_timer(0.2, self.publish_comparison_markers)  # 5 Hz comparison markers
        # self.create_timer(0.5, self.update_plot)        # 2 Hz plot update

        # Add Nav2 completion tracking
        self.nav2_completed = False
        self.nav2_failed = False
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_timer(1.0, self.monitor_velocity_relationships)

        
    def monitor_velocity_relationships(self):
        """Log key velocity relationships"""
        if len(self.ekf_velocities_with_time) > 0 and len(self.planned_velocities_with_time) > 0:
            latest_ekf = self.ekf_velocities_with_time[-1][1]  # linear v
            latest_planned = self.planned_velocities_with_time[-1][1]
            
            self.get_logger().info(
                f"Velocity Comparison | EKF: {latest_ekf:.2f} m/s | "
                f"Planned: {latest_planned:.2f} m/s | "
                f"Ratio: {latest_ekf/latest_planned:.2f}"
            )

    def transform_pose(self, pose, from_frame, to_frame):
        try:
            transform = self.tf_buffer.lookup_transform(
                to_frame,
                from_frame,
                rclpy.time.Time())
            
            pose_stamped = tf2_geometry_msgs.PoseStamped()
            pose_stamped.pose = pose
            pose_stamped.header.frame_id = from_frame
            pose_stamped.header.stamp = self.get_clock().now().to_msg()
            
            transformed_pose = tf2_geometry_msgs.do_transform_pose(
                pose_stamped, transform)
            
            return transformed_pose.pose
        except Exception as e:
            self.get_logger().warn(f"Could not transform pose: {str(e)}")
            return None


    def nav2_path_callback(self, msg):
        """Store Nav2's planned path with enhanced visualization"""
        current_time = self.get_clock().now().to_msg()
        timestamp_sec = current_time.sec + current_time.nanosec * 1e-9
        
        current_path = []
        current_path_with_time = []

        for pose in msg.poses:
            # Extract x and y from each pose in the path
            x = pose.pose.position.x
            y = pose.pose.position.y
            current_path.append((x, y))
            current_path_with_time.append((timestamp_sec, x, y))
            
        # Update previous path if this is the first message
        if not self.prev_nav2_path_positions:
            self.prev_nav2_path_positions = current_path.copy()
            self.nav2_path_positions_with_time = current_path_with_time.copy()
            
        # Find the difference between previous and current path
        if len(current_path) < len(self.prev_nav2_path_positions):
            # Number of positions removed
            num_removed = len(self.prev_nav2_path_positions) - len(current_path)
            # Get the removed positions (from the start of previous path)
            removed_positions = self.prev_nav2_path_positions[:num_removed]
            removed_positions_with_time = self.nav2_path_positions_with_time[:num_removed]
            # Add them to history
            self.nav2_full_path_history.extend(removed_positions)
            self.nav2_full_path_history_with_time.extend(removed_positions_with_time)
            
        # Update current and previous paths
        self.prev_nav2_path_positions = current_path.copy()
        self.nav2_path_positions = current_path.copy()
        self.nav2_path_positions_with_time = current_path_with_time.copy()
        


        self.nav2_path_received = True
        self.get_logger().info(f"Nav2 path received with {len(self.nav2_path_positions)} points")
        self.get_logger().info(f"Full path history now has {len(self.nav2_full_path_history)} points")

        # Store the full path message for later use
        self.nav2_path_msg = msg

        # Publish Nav2 path for RViz visualization
        nav2_path_msg = Path()
        nav2_path_msg.header.frame_id = 'map'
        nav2_path_msg.header.stamp = self.get_clock().now().to_msg()
        nav2_path_msg.poses = msg.poses
        self.path_raw_pub.publish(nav2_path_msg)



    def setup_plot_lines(self):
        """Initialize all plot lines with empty data"""
        self.raw_line, = self.ax.plot([], [], 'r--', label='Raw Odometry', alpha=0.5)
        self.ekf_line, = self.ax.plot([], [], 'g-', label='EKF Filtered')
        self.eif_line, = self.ax.plot([], [], 'b-', label='EIF Filtered', alpha=0.7)
        self.amcl_line, = self.ax.plot([], [], 'm-', label='AMCL Pose')
        self.gt_line, = self.ax.plot([], [], 'k-', label='Ground Truth', linewidth=2)
        self.nav2_path_line, = self.ax.plot([], [], 'c--', label='Nav2 Plan', alpha=0.6)
        self.ax.legend()
        self.ax.grid(True)

    def odom_callback(self, msg: Odometry):
        """
        1) Add noise to raw odom, append to raw positions and velocities
        2) Perform EKF update with odometry pose AND velocity measurements
        3) Perform EIF update with odometry measurements
        4) Publish EKF-filtered odom
        5) Publish paths for visualization
        """
        # 1) Extract raw odometry data + add artificial noise
        if not hasattr(self, 'raw_positions'):
            self.raw_positions = []
        if not hasattr(self, 'raw_velocities_with_time'):
            self.raw_velocities_with_time = []

        # Get current timestamp
        current_time = self.get_clock().now().to_msg()
        timestamp_sec = current_time.sec + current_time.nanosec * 1e-9

        # Add noise to pose measurements
        noise_std_pose = [0.1, 0.1, 0.05]  # x, y, theta
        noisy_x = msg.pose.pose.position.x + np.random.normal(0, noise_std_pose[0])
        noisy_y = msg.pose.pose.position.y + np.random.normal(0, noise_std_pose[1])
        noisy_theta = self.quaternion_to_yaw(msg.pose.pose.orientation) \
                    + np.random.normal(0, noise_std_pose[2])
        self.raw_positions.append((noisy_x, noisy_y))

        # Get velocity measurements (add smaller noise since velocities are typically cleaner)
        noise_std_vel = [0.05, 0.02]  # v, omega
        v_measured = msg.twist.twist.linear.x + np.random.normal(0, noise_std_vel[0])
        omega_measured = msg.twist.twist.angular.z + np.random.normal(0, noise_std_vel[1])
        self.raw_velocities_with_time.append((timestamp_sec, v_measured, omega_measured))

        # 2) EKF Update with odometry (both pose and velocity)
        # Measurement vector [x, y, θ, v, ω]
        z = np.array([noisy_x, noisy_y, noisy_theta, v_measured, omega_measured])
        
        # Measurement matrix (maps state to measurements)
        H = np.array([[1, 0, 0, 0, 0],   # x measurement
                    [0, 1, 0, 0, 0],   # y measurement
                    [0, 0, 1, 0, 0],   # θ measurement
                    [0, 0, 0, 1, 0],   # v measurement
                    [0, 0, 0, 0, 1]])  # ω measurement
        
        # Measurement noise matrix - higher uncertainty on position than velocity
        R_odom = np.diag([0.1, 0.1, 0.05, 0.05, 0.02])  # x,y,θ,v,ω

        # Kalman update equations
        y = z - H @ self.ekf_state  # Innovation
        S = H @ self.ekf_covariance @ H.T + R_odom  # Innovation covariance
        K = self.ekf_covariance @ H.T @ np.linalg.inv(S)  # Kalman gain
        
        # State and covariance update
        self.ekf_state += K @ y
        self.ekf_covariance = (np.eye(5) - K @ H) @ self.ekf_covariance

        # 3) EIF Update with odometry measurements
        i = H.T @ np.linalg.inv(R_odom) @ H  # Information matrix update
        I = H.T @ np.linalg.inv(R_odom) @ z  # Information state update
        self.eif_information_matrix += i
        self.eif_information_state += I

        # 4) Publish EKF-filtered odometry
        self.publish_filtered_odom()

        # 5) Publish paths for visualization
        # Raw path
        raw_pose = PoseStamped()
        raw_pose.header.frame_id = 'odom'
        raw_pose.header.stamp = current_time
        raw_pose.pose.position.x = noisy_x
        raw_pose.pose.position.y = noisy_y
        raw_pose.pose.orientation = self.yaw_to_quaternion(noisy_theta)
        self.raw_path.poses.append(raw_pose)
        self.path_raw_pub.publish(self.raw_path)

        # EKF path update
        self.ekf_positions.append((self.ekf_state[0], self.ekf_state[1]))
        ekf_pose = PoseStamped()
        ekf_pose.header.frame_id = 'odom'
        ekf_pose.header.stamp = current_time
        ekf_pose.pose.position.x = self.ekf_state[0]
        ekf_pose.pose.position.y = self.ekf_state[1]
        ekf_pose.pose.orientation = self.yaw_to_quaternion(self.ekf_state[2])
        self.ekf_path.poses.append(ekf_pose)
        self.path_ekf_pub.publish(self.ekf_path)

        # EIF state recovery and path update
        try:
            eif_cov = np.linalg.inv(self.eif_information_matrix)
            eif_state = eif_cov @ self.eif_information_state
            eif_state[2] = self.normalize_angle(eif_state[2])  # Normalize angle

            current_time = self.get_clock().now().to_msg()
            timestamp_sec = current_time.sec + current_time.nanosec * 1e-9
            self.eif_positions.append((eif_state[0], eif_state[1]))
            self.eif_positions_with_time.append((timestamp_sec, eif_state[0], eif_state[1])) 

            eif_pose = PoseStamped()
            eif_pose.header.frame_id = 'odom'
            eif_pose.header.stamp = current_time
            eif_pose.pose.position.x = eif_state[0]
            eif_pose.pose.position.y = eif_state[1]
            eif_pose.pose.orientation = self.yaw_to_quaternion(eif_state[2])
            self.eif_path.poses.append(eif_pose)
            self.path_eif_pub.publish(self.eif_path)

            
            self.eif_velocities_with_time.append(
                (timestamp_sec, eif_state[3], eif_state[4])) 
        except np.linalg.LinAlgError:
            self.get_logger().warn("Failed to invert EIF information matrix in odom_callback")

        self.get_logger().debug(
            f"Odom update - Position: ({self.ekf_state[0]:.2f}, {self.ekf_state[1]:.2f}) "
            f"Velocity: {self.ekf_state[3]:.2f} m/s, {np.degrees(self.ekf_state[4]):.1f} deg/s"
        )

    def cmd_vel_callback(self, msg: TwistStamped):
        """Track Nav2's velocity commands for plotting"""
        self.last_cmd_vel = msg
        
        # Record command velocities for analysis
        current_time = self.get_clock().now().nanoseconds * 1e-9
        self.nav2_cmd_vel_times.append(current_time)
        self.nav2_cmd_vel_linear.append(msg.twist.linear.x)
        self.nav2_cmd_vel_angular.append(msg.twist.angular.z)

        # Use cmd_vel directly as planned velocity
        self.planned_velocities_with_time.append(
            (current_time, msg.twist.linear.x, msg.twist.angular.z))

    def send_nav2_goal(self):
        """Send goal to Nav2 using action client."""
        if self.goal_sent or self.nav2_completed or self.nav2_failed:
            return

        if not self.nav2_client.wait_for_server(timeout_sec=1.0):
            self.get_logger().warn("Nav2 action server not available")
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose.header.frame_id = 'map'  # Must be 'map' for AMCL
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose.pose.position.x = float(self.goal[0])
        goal_msg.pose.pose.position.y = float(self.goal[1])
        goal_msg.pose.pose.orientation.w = 1.0  # Default orientation

        self.get_logger().info("Sending goal to Nav2...")
        send_goal_future = self.nav2_client.send_goal_async(
            goal_msg,
            feedback_callback=self.nav2_feedback_callback)
        send_goal_future.add_done_callback(self.nav2_goal_response_callback)
        self.goal_sent = True

    def nav2_goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Nav2 goal rejected')
            self.nav2_failed = True
            return
            
        self.get_logger().info('Nav2 goal accepted')
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.nav2_result_callback)

    def nav2_result_callback(self, future):
        result = future.result().result
        self.nav2_completed = True
        self.get_logger().info(f'Nav2 result: {result}')
        
        # Don't shutdown here - let the main loop handle completion
        if result.error_code != 0:
            self.get_logger().error(f'Navigation failed with error: {result.error_msg}')

    def plot_position_vs_time(self):
        """Create 3D plot of x,y position vs time for the planned path"""
        if not self.nav2_full_path_history_with_time and not self.nav2_path_positions_with_time:
            self.get_logger().warn("No path data available for time plot")
            return

        # Combine history and current path
        full_path = self.nav2_full_path_history_with_time + self.nav2_path_positions_with_time
        
        # Extract data for plotting
        timestamps = [point[0] for point in full_path]
        x_positions = [point[1] for point in full_path]
        y_positions = [point[2] for point in full_path]
        
        # Normalize timestamps to start from 0
        if timestamps:
            min_time = min(timestamps)
            timestamps = [t - min_time for t in timestamps]
        
        # Create 3D plot
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot the path in 3D
        ax.plot(timestamps, x_positions, y_positions, 'b-', linewidth=2, label='Path')
        
        # Mark start and end points
        if len(full_path) > 0:
            # Start point (first point)
            ax.scatter(timestamps[0], x_positions[0], y_positions[0], 
                    c='g', marker='o', s=100, label='Start')
            # End point (last point)
            ax.scatter(timestamps[-1], x_positions[-1], y_positions[-1], 
                    c='r', marker='o', s=100, label='Goal')
        
        # Set labels and title
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('X Position (m)')
        ax.set_zlabel('Y Position (m)')
        ax.set_title('3D Path Trajectory Over Time')
        ax.legend()
        
        # Set view angle for better visualization
        ax.view_init(elev=30, azim=45)
        
        # Save plot
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        plot_filename = f"nav2_3d_path_{timestamp}.png"
        plt.savefig(plot_filename, dpi=300)
        self.get_logger().info(f"Saved 3D path plot to {plot_filename}")
        
        # Save data to CSV (same as before)
        csv_filename = f"nav2_position_vs_time_{timestamp}.csv"
        try:
            with open(csv_filename, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['timestamp', 'x_position', 'y_position'])
                for point in full_path:
                    writer.writerow(point)
            self.get_logger().info(f"Saved position vs time data to {csv_filename}")
        except Exception as e:
            self.get_logger().error(f"Failed to save CSV: {str(e)}")
        
        if plt.isinteractive():
            plt.show()
        plt.close()

    def generate_final_plots(self):
        """Generate and save comparison plots after navigation completes"""

        self.plot_nav2_path()
        self.plot_position_vs_time()
        self.plot_ekf_vs_plan()
        self.plot_eif_vs_plan()
        self.plot_velocities()
        
        # Only plot comparison if we have enough data
        min_data_points = 10
        if (len(self.raw_positions) >= min_data_points and 
            len(self.ekf_positions) >= min_data_points and
            len(self.eif_positions) >= min_data_points and
            len(self.amcl_positions) >= min_data_points and 
            len(self.gt_positions) >= min_data_points):
            self.plot_comparison()
        else:
            self.get_logger().warn("Skipping comparison plot due to insufficient data")

    def nav2_feedback_callback(self, feedback_msg):
        feedback = feedback_msg.feedback
        distance = feedback.distance_remaining
        self.get_logger().info(f'Distance to goal: {distance:.2f}m')
        # Consider goal reached if within 0.15m
        if distance < 0.15 and not self.goal_reached:
            self.goal_reached = True
            self.get_logger().info("Approximate goal reached!")

    def goal_response(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Goal rejected.')
            return
        self.get_logger().info('Goal accepted by Nav2.')
        goal_handle.get_result_async().add_done_callback(self.result_callback)

    def result_callback(self, future):
        result = future.result().result
        self.get_logger().info(f'Nav2 navigation result: {result}')
        if not self.goal_reached:  # If not already shown by our controller
            self.plot_comparison()


    def plot_comparison(self):
        """Generate comparison plots when goal is reached"""
        # Wait until we have at least 10 data points
        min_data_points = 10

        # Debug logging to show which lists have insufficient data
        data_status = {
            'raw_positions': len(self.raw_positions),
            'ekf_positions': len(self.ekf_positions),
            'eif_positions': len(self.eif_positions),
            'amcl_positions': len(self.amcl_positions),
            'gt_positions': len(self.gt_positions)
        }
        self.get_logger().info(f"Data status before plotting: {data_status}")

        if (len(self.raw_positions) < min_data_points or 
            len(self.ekf_positions) < min_data_points or
            len(self.eif_positions) < min_data_points or
            len(self.amcl_positions) < min_data_points or 
            len(self.gt_positions) < min_data_points):
            self.get_logger().warn(f"Not enough data to generate plots (need at least {min_data_points} points)")
            return
            
        # Convert to numpy arrays
        raw = np.array(self.raw_positions[-1000:])  # Limit to last 1000 points
        ekf = np.array(self.ekf_positions[-1000:])
        eif = np.array(self.eif_positions[-1000:])
        amcl = np.array(self.amcl_positions[-1000:])
        gt = np.array(self.gt_positions[-1000:])

        # Plot 1: Trajectory comparison
        plt.figure(figsize=(18, 8))
        # Plot 1: EKF Comparison
        plt.subplot(1, 2, 1)
        plt.plot(gt[:, 0], gt[:, 1], 'k-', label='Ground Truth', linewidth=2)
        plt.plot(raw[:, 0], raw[:, 1], 'r--', label='Raw Odometry', alpha=0.5)
        plt.plot(ekf[:, 0], ekf[:, 1], 'g-', label='EKF Filtered')
        plt.plot(amcl[:, 0], amcl[:, 1], 'm-', label='AMCL Pose')
        plt.plot(gt[0,0], gt[0,1], 'bo', markersize=10, label='Start')
        plt.plot(self.goal[0], self.goal[1], 'ro', markersize=10, label='Goal')
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("EKF vs Ground Truth Comparison")
        plt.grid()
        plt.legend()
        plt.axis('equal')


        # Plot 2: EIF Comparison
        plt.subplot(1, 2, 2)
        plt.plot(gt[:, 0], gt[:, 1], 'k-', label='Ground Truth', linewidth=2)
        plt.plot(raw[:, 0], raw[:, 1], 'r--', label='Raw Odometry', alpha=0.5)
        plt.plot(eif[:, 0], eif[:, 1], 'b-', label='EIF Filtered', alpha=0.7)
        plt.plot(amcl[:, 0], amcl[:, 1], 'm-', label='AMCL Pose')
        plt.plot(gt[0,0], gt[0,1], 'bo', markersize=10, label='Start')
        plt.plot(self.goal[0], self.goal[1], 'ro', markersize=10, label='Goal')
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("EIF vs Ground Truth Comparison")
        plt.grid()
        plt.legend()
        plt.axis('equal')
        
        plt.tight_layout()


        plt.savefig("filter_comparison.png")
    
        # Error comparison plot
        plt.figure(figsize=(12, 6))
        
        min_len = min(len(gt), len(ekf), len(eif), len(amcl))
        time_steps = np.arange(min_len)
        
        ekf_errors = np.linalg.norm(gt[:min_len] - ekf[:min_len], axis=1)
        eif_errors = np.linalg.norm(gt[:min_len] - eif[:min_len], axis=1)
        amcl_errors = np.linalg.norm(gt[:min_len] - amcl[:min_len], axis=1)
        
        plt.plot(time_steps, ekf_errors, 'g-', label='EKF Error (m)')
        plt.plot(time_steps, eif_errors, 'b-', label='EIF Error (m)')
        plt.plot(time_steps, amcl_errors, 'm-', label='AMCL Error (m)')
        
        plt.xlabel("Time Step")
        plt.ylabel("Position Error (m)")
        plt.title("Position Error Comparison Relative to Ground Truth")
        plt.grid()
        plt.legend()
        plt.savefig("error_comparison.png")
        
        plt.show()
        self.get_logger().info("Comparison plots generated and saved")

    def ground_truth_callback(self, msg: Odometry):
        """Store ground truth pose for comparison."""
        self.get_logger().info(f"Ground truth: {msg.pose.pose.position.x}, {msg.pose.pose.position.y}")
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        self.ground_truth_pose = (x, y)
        self.gt_positions.append([x, y])  # Ensure this is a list of [x,y] pairs
        
        # Publish ground truth path
        gt_pose = PoseStamped()
        gt_pose.header = msg.header
        gt_pose.pose = msg.pose.pose
        self.gt_path.poses.append(gt_pose)
        self.path_gt_pub.publish(self.gt_path)
        self.get_logger().debug(f"Ground truth collected - Total: {len(self.gt_positions)}")

    def publish_comparison_markers(self):
        """Publish RViz markers showing current positions of all estimates."""
        if not self.ground_truth_pose:
            return
            
        marker_array = MarkerArray()
        
        # Ground truth marker
        gt_marker = Marker()
        gt_marker.header.frame_id = 'map'
        gt_marker.header.stamp = self.get_clock().now().to_msg()
        gt_marker.ns = 'comparison'
        gt_marker.id = 0
        gt_marker.type = Marker.SPHERE
        gt_marker.action = Marker.ADD
        gt_marker.pose.position.x = self.ground_truth_pose[0]
        gt_marker.pose.position.y = self.ground_truth_pose[1]
        gt_marker.pose.position.z = 0.1
        gt_marker.pose.orientation.w = 1.0
        gt_marker.scale.x = 0.3
        gt_marker.scale.y = 0.3
        gt_marker.scale.z = 0.3
        gt_marker.color = ColorRGBA(r=0.0, g=0.0, b=0.0, a=1.0)  # Black
        marker_array.markers.append(gt_marker)
        
        # EKF marker (transformed to map frame if needed)
        if len(self.ekf_positions) > 0:
            ekf_marker = Marker()
            ekf_marker.header.frame_id = 'odom'  # Assuming EKF is in odom frame
            ekf_marker.header.stamp = self.get_clock().now().to_msg()
            ekf_marker.ns = 'comparison'
            ekf_marker.id = 1
            ekf_marker.type = Marker.SPHERE
            ekf_marker.action = Marker.ADD
            ekf_marker.pose.position.x = self.ekf_state[0]
            ekf_marker.pose.position.y = self.ekf_state[1]
            ekf_marker.pose.position.z = 0.1
            ekf_marker.pose.orientation = self.yaw_to_quaternion(self.ekf_state[2])
            ekf_marker.scale.x = 0.25
            ekf_marker.scale.y = 0.25
            ekf_marker.scale.z = 0.25
            ekf_marker.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)  # Green
            marker_array.markers.append(ekf_marker)
        
        # AMCL marker
        if self.amcl_pose:
            amcl_marker = Marker()
            amcl_marker.header.frame_id = 'map'
            amcl_marker.header.stamp = self.get_clock().now().to_msg()
            amcl_marker.ns = 'comparison'
            amcl_marker.id = 2
            amcl_marker.type = Marker.SPHERE
            amcl_marker.action = Marker.ADD
            amcl_marker.pose.position.x = self.amcl_pose[0]
            amcl_marker.pose.position.y = self.amcl_pose[1]
            amcl_marker.pose.position.z = 0.1
            amcl_marker.pose.orientation.w = 1.0
            amcl_marker.scale.x = 0.25
            amcl_marker.scale.y = 0.25
            amcl_marker.scale.z = 0.25
            amcl_marker.color = ColorRGBA(r=1.0, g=0.0, b=1.0, a=1.0)  # Magenta
            marker_array.markers.append(amcl_marker)
        
        self.comparison_marker_pub.publish(marker_array)

    def amcl_callback(self, msg: Odometry):
        """
        Fuse map‐based pose from AMCL (or any localization node)
        as a measurement into the EKF.
        """
        # 1) Extract AMCL pose measurement (x_map, y_map, θ_map)
        self.get_logger().info(f"AMCL position: {msg.pose.pose.position.x}, {msg.pose.pose.position.y}")
        x_map = msg.pose.pose.position.x
        y_map = msg.pose.pose.position.y
        theta_map = self.quaternion_to_yaw(msg.pose.pose.orientation)
        self.amcl_pose = (x_map, y_map, theta_map)
        self.amcl_positions.append([x_map, y_map])

        # Publish AMCL path
        amcl_pose = PoseStamped()
        amcl_pose.header = msg.header
        amcl_pose.pose = msg.pose.pose
        self.amcl_path.poses.append(amcl_pose)
        self.path_amcl_pub.publish(self.amcl_path)

        # Rest of the AMCL callback remains the same...
        # 2) Extract AMCL covariance (assume msg.covariance is 36‐length)
        cov = msg.pose.covariance  # a flat 36‐element array
        R_map = np.diag([cov[0], cov[7], cov[35]])  # x, y, θ

        # 3) EKF update using map measurement
        z_map = np.array([x_map, y_map, theta_map])
        H_map = np.array([[1, 0, 0, 0, 0],
                          [0, 1, 0, 0, 0],
                          [0, 0, 1, 0, 0]])
        y = z_map - H_map @ self.ekf_state
        S = H_map @ self.ekf_covariance @ H_map.T + R_map
        K = self.ekf_covariance @ H_map.T @ np.linalg.inv(S)
        self.ekf_state += K @ y
        self.ekf_covariance = (np.eye(5) - K @ H_map) @ self.ekf_covariance

        # 4) EIF update using map measurement
        i_map = H_map.T @ np.linalg.inv(R_map) @ H_map
        I_map = H_map.T @ np.linalg.inv(R_map) @ z_map
        self.eif_information_matrix += i_map
        self.eif_information_state += I_map

        # Recover EIF state and append to path
        eif_cov = np.linalg.inv(self.eif_information_matrix)
        eif_state = eif_cov @ self.eif_information_state
        eif_state[2] = self.normalize_angle(eif_state[2])
        current_time = self.get_clock().now().to_msg()
        timestamp_sec = current_time.sec + current_time.nanosec * 1e-9
        self.eif_positions.append((eif_state[0], eif_state[1]))
        self.eif_positions_with_time.append((timestamp_sec, eif_state[0], eif_state[1]))

        eif_pose = PoseStamped()
        eif_pose.header = msg.header
        eif_pose.pose.position.x = eif_state[0]
        eif_pose.pose.position.y = eif_state[1]
        eif_pose.pose.orientation = self.yaw_to_quaternion(eif_state[2])
        self.eif_path.poses.append(eif_pose)
        self.path_eif_pub.publish(self.eif_path)

        current_time = self.get_clock().now().to_msg()
        timestamp_sec = current_time.sec + current_time.nanosec * 1e-9
        self.eif_velocities_with_time.append(
            (timestamp_sec, eif_state[3], eif_state[4]))

        # 5) Publish updated EKF‐filtered odometry again
        self.publish_filtered_odom()


        # 6) Record map‐corrected EKF pose for plotting
        self.ekf_positions.append((self.ekf_state[0], self.ekf_state[1]))
        ekf_pose = PoseStamped()
        ekf_pose.header = msg.header
        ekf_pose.pose.position.x = self.ekf_state[0]
        ekf_pose.pose.position.y = self.ekf_state[1]
        ekf_pose.pose.orientation = self.yaw_to_quaternion(self.ekf_state[2])
        self.ekf_path.poses.append(ekf_pose)
        self.path_ekf_pub.publish(self.ekf_path)
        self.get_logger().debug(f"AMCL pose collected - Total: {len(self.amcl_positions)}")

    def plot_nav2_path(self):
        """Plot and save Nav2 planned path data"""
        # Plot both current path and full history
        print(f"Current path points: {len(self.nav2_path_positions)}")
        print(f"History points: {len(self.nav2_full_path_history)}")
        
        if not self.nav2_path_positions and not self.nav2_full_path_history:
            self.get_logger().warn("No Nav2 path data available to plot")
            return

        # Combine history and current path for plotting
        full_path = self.nav2_full_path_history + self.nav2_path_positions
        nav2_path = np.array(full_path)
        
        # ... rest of the plotting function remains the same ...
        # Generate timestamp for filenames
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        
        # Save data to CSV
        csv_filename = f"nav2_full_plan_{timestamp}.csv"
        try:
            with open(csv_filename, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['x_position', 'y_position', 'segment'])  # segment: 0=history, 1=current
                for i, point in enumerate(full_path):
                    segment = 0 if i < len(self.nav2_full_path_history) else 1
                    writer.writerow([point[0], point[1], segment])
            self.get_logger().info(f"Saved full Nav2 path data to {csv_filename}")
        except Exception as e:
            self.get_logger().error(f"Failed to save CSV: {str(e)}")

        # Create plot
        plt.figure(figsize=(10, 8))
        if len(self.nav2_full_path_history) > 0:
            hist_path = np.array(self.nav2_full_path_history)
            plt.plot(hist_path[:, 0], hist_path[:, 1], 'm-', label='Path History', alpha=0.7)
        if len(self.nav2_path_positions) > 0:
            curr_path = np.array(self.nav2_path_positions)
            plt.plot(curr_path[:, 0], curr_path[:, 1], 'c-', label='Current Path', linewidth=2)
        
        # Mark start and end points
        if len(full_path) > 0:
            plt.plot(full_path[0][0], full_path[0][1], 'go', markersize=10, label='Start')
            plt.plot(full_path[-1][0], full_path[-1][1], 'ro', markersize=10, label='Goal')
        
        plt.title("Complete Nav2 Path History")
        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.grid(True)
        plt.legend()
        plt.axis('equal')
        
        plot_filename = f"nav2_full_plan_{timestamp}.png"
        plt.savefig(plot_filename, dpi=300)
        self.get_logger().info(f"Saved full Nav2 plan plot to {plot_filename}")
        
        if plt.isinteractive():
            plt.show()
        plt.close()

    def publish_filtered_odom(self):
        """
        Publish the EKF's current state as nav_msgs/Odometry on /odometry/filtered
        """
        current_time = self.get_clock().now().to_msg()
        timestamp_sec = current_time.sec + current_time.nanosec * 1e-9
        
        ekf_msg = Odometry()
        ekf_msg.header.stamp = current_time
        ekf_msg.header.frame_id = 'odom'
        ekf_msg.child_frame_id = 'base_footprint'

        ekf_msg.pose.pose.position.x = self.ekf_state[0]
        ekf_msg.pose.pose.position.y = self.ekf_state[1]
        ekf_msg.pose.pose.orientation = self.yaw_to_quaternion(self.ekf_state[2])
        ekf_msg.twist.twist.linear.x = self.ekf_state[3]
        ekf_msg.twist.twist.angular.z = self.ekf_state[4]

        # Fill pose covariance (only x,y,θ entries)
        ekf_msg.pose.covariance[0] = self.ekf_covariance[0, 0]
        ekf_msg.pose.covariance[7] = self.ekf_covariance[1, 1]
        ekf_msg.pose.covariance[35] = self.ekf_covariance[2, 2]

        self.filtered_odom_pub.publish(ekf_msg)
        self.ekf_positions_with_time.append((timestamp_sec, self.ekf_state[0], self.ekf_state[1]))

        # Store EKF velocities
        current_time = self.get_clock().now().to_msg()
        timestamp_sec = current_time.sec + current_time.nanosec * 1e-9
        self.ekf_velocities_with_time.append(
            (timestamp_sec, self.ekf_state[3], self.ekf_state[4]))




    def plot_eif_vs_plan(self):
        """Plot comprehensive comparison between EIF estimates and Nav2 plan including:
        - Velocity comparisons (linear and angular)
        - Position comparisons (x and y coordinates)
        """
        # Check if we have enough data for velocity comparison
        velocity_data_available = bool(self.eif_velocities_with_time and self.planned_velocities_with_time)
        
        # Check if we have enough data for position comparison
        position_data_available = bool(self.eif_positions_with_time and 
                                    (self.nav2_full_path_history_with_time or self.nav2_path_positions_with_time))
        
        if not velocity_data_available and not position_data_available:
            self.get_logger().warn("Not enough data for any EIF vs plan comparison")
            return
        
        # Create figure with appropriate size based on what we're plotting
        if velocity_data_available and position_data_available:
            plt.figure(figsize=(18, 12))
            num_rows = 2
        else:
            plt.figure(figsize=(18, 6))
            num_rows = 1
        
        # Plot velocity comparisons if data is available
        if velocity_data_available:
            # Linear velocity comparison
            plt.subplot(num_rows, 2, 1)
            eif_t = [x[0] for x in self.eif_velocities_with_time]
            eif_lin = [x[1] for x in self.eif_velocities_with_time]
            planned_t = [x[0] for x in self.planned_velocities_with_time]
            planned_lin = [x[1] for x in self.planned_velocities_with_time]
            
            min_vel_time = min(min(eif_t), min(planned_t))
            eif_t = [t - min_vel_time for t in eif_t]
            planned_t = [t - min_vel_time for t in planned_t]
            
            plt.plot(eif_t, eif_lin, 'b-', label='EIF Velocity')
            plt.plot(planned_t, planned_lin, 'k--', label='Cmd_vel Velocity')
            plt.ylabel('Linear Velocity (m/s)')
            plt.xlabel('Time (s)')
            plt.title('EIF vs Commanded Linear Velocity')
            plt.legend()
            plt.grid(True)
            
            # Angular velocity comparison
            plt.subplot(num_rows, 2, 2)
            eif_ang = [x[2] for x in self.eif_velocities_with_time]
            planned_ang = [x[2] for x in self.planned_velocities_with_time]
            
            plt.plot(eif_t, eif_ang, 'b-', label='EIF Angular Velocity')
            plt.plot(planned_t, planned_ang, 'k--', label='Cmd_vel Angular Velocity')
            plt.ylabel('Angular Velocity (rad/s)')
            plt.xlabel('Time (s)')
            plt.title('EIF vs Commanded Angular Velocity')
            plt.legend()
            plt.grid(True)
        
        # Plot position comparisons if data is available
        if position_data_available:
            # Determine subplot positions based on what else we're plotting
            if velocity_data_available:
                pos_start = 3  # Start plotting positions in second row
            else:
                pos_start = 1  # Plot positions in first row
            
            # Plot X position comparison
            plt.subplot(num_rows, 2, pos_start)
            
            # Combine full plan history with current path
            full_plan = self.nav2_full_path_history_with_time + self.nav2_path_positions_with_time
            plan_times = [point[0] for point in full_plan]
            plan_x = [point[1] for point in full_plan]
            
            # Get EIF position data
            eif_times = [x[0] for x in self.eif_positions_with_time]
            eif_x = [x[1] for x in self.eif_positions_with_time]
            
            # Normalize timestamps
            min_pos_time = min(min(plan_times), min(eif_times))
            plan_times = [t - min_pos_time for t in plan_times]
            eif_times = [t - min_pos_time for t in eif_times]
            
            plt.plot(plan_times, plan_x, 'r-', label='Planned X', alpha=0.7)
            plt.plot(eif_times, eif_x, 'b--', label='EIF X', linewidth=2)
            plt.xlabel('Time (s)')
            plt.ylabel('X Position (m)')
            plt.title('EIF vs Planned X Position')
            plt.grid(True)
            plt.legend()
            
            # Plot Y position comparison
            plt.subplot(num_rows, 2, pos_start+1)
            plan_y = [point[2] for point in full_plan]
            eif_y = [x[2] for x in self.eif_positions_with_time]
            
            plt.plot(plan_times, plan_y, 'r-', label='Planned Y', alpha=0.7)
            plt.plot(eif_times, eif_y, 'g--', label='EIF Y', linewidth=2)
            plt.xlabel('Time (s)')
            plt.ylabel('Y Position (m)')
            plt.title('EIF vs Planned Y Position')
            plt.grid(True)
            plt.legend()
        
        # Adjust layout and save plot
        plt.tight_layout()
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        plot_filename = f"eif_comprehensive_comparison_{timestamp}.png"
        plt.savefig(plot_filename, dpi=300)
        self.get_logger().info(f"Saved comprehensive EIF comparison plot to {plot_filename}")
        
        if plt.isinteractive():
            plt.show()
        plt.close()

    def plot_velocities(self):
        """Plot EKF and EIF velocities compared to cmd_vel"""
        has_ekf = len(self.ekf_velocities_with_time) > 1
        has_eif = len(self.eif_velocities_with_time) > 1
        has_planned = len(self.planned_velocities_with_time) > 1
        
        if not (has_ekf or has_eif or has_planned):
            self.get_logger().warn("Not enough velocity data to generate plots")
            return

        try:
            # Create figure with two subplots
            plt.figure(figsize=(18, 6))
            
            # Linear velocity comparison
            plt.subplot(1, 2, 1)
            if self.ekf_velocities_with_time:
                ekf_t = [x[0] for x in self.ekf_velocities_with_time]
                ekf_lin = [x[1] for x in self.ekf_velocities_with_time]
                min_time = min(ekf_t)
                ekf_t = [t - min_time for t in ekf_t]
                plt.plot(ekf_t, ekf_lin, 'g-', label='EKF Velocity')
            
            if self.planned_velocities_with_time:
                planned_t = [x[0] for x in self.planned_velocities_with_time]
                planned_lin = [x[1] for x in self.planned_velocities_with_time]
                min_time = min(min_time, min(planned_t))
                planned_t = [t - min_time for t in planned_t]
                plt.plot(planned_t, planned_lin, 'k--', label='Cmd_vel Velocity')
            
            plt.ylabel('Linear Velocity (m/s)')
            plt.xlabel('Time (s)')
            plt.title('EKF vs Commanded Linear Velocity')
            plt.legend()
            plt.grid(True)
            
            # Angular velocity comparison
            plt.subplot(1, 2, 2)
            if self.ekf_velocities_with_time:
                ekf_t = [x[0] for x in self.ekf_velocities_with_time]
                ekf_ang = [x[2] for x in self.ekf_velocities_with_time]
                min_time = min(ekf_t)
                ekf_t = [t - min_time for t in ekf_t]
                plt.plot(ekf_t, ekf_ang, 'b-', label='EKF Angular Velocity')
            
            if self.planned_velocities_with_time:
                planned_t = [x[0] for x in self.planned_velocities_with_time]
                planned_ang = [x[2] for x in self.planned_velocities_with_time]
                min_time = min(min_time, min(planned_t))
                planned_t = [t - min_time for t in planned_t]
                plt.plot(planned_t, planned_ang, 'k--', label='Cmd_vel Angular Velocity')
            
            plt.ylabel('Angular Velocity (rad/s)')
            plt.xlabel('Time (s)')
            plt.title('EKF vs Commanded Angular Velocity')
            plt.legend()
            plt.grid(True)
            
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            plot_filename = f"velocity_comparison_{timestamp}.png"
            plt.savefig(plot_filename, dpi=300)
            self.get_logger().info(f"Saved velocity plot to {plot_filename}")
            
        except Exception as e:
            self.get_logger().error(f"Failed to generate velocity plot: {str(e)}")



    def plot_ekf_vs_plan(self):
        """Plot comparison between EKF estimated poses and Nav2 planned path"""
        if not self.ekf_positions_with_time or not self.nav2_full_path_history_with_time:
            self.get_logger().warn("Not enough data for EKF vs plan comparison")
            return
        
        # Create figure
        plt.figure(figsize=(12, 8))
        
        # Plot Nav2 plan (both history and current)
        full_plan = self.nav2_full_path_history_with_time + self.nav2_path_positions_with_time
        plan_times = [point[0] for point in full_plan]
        plan_x = [point[1] for point in full_plan]
        plan_y = [point[2] for point in full_plan]
        
        # Normalize timestamps to start from 0
        if plan_times:
            min_time = min(plan_times[0], self.ekf_positions_with_time[0][0])
            plan_times = [t - min_time for t in plan_times]
        
        plt.plot(plan_times, plan_x, 'r-', label='Planned X', alpha=0.7)
        plt.plot(plan_times, plan_y, 'r-', label='Planned Y', alpha=0.7)
        
        # Plot EKF estimates
        ekf_times = [point[0] for point in self.ekf_positions_with_time]
        ekf_x = [point[1] for point in self.ekf_positions_with_time]
        ekf_y = [point[2] for point in self.ekf_positions_with_time]
        
        if ekf_times:
            ekf_times = [t - min_time for t in ekf_times]
        
        plt.plot(ekf_times, ekf_x, 'b--', label='EKF X', linewidth=2)
        plt.plot(ekf_times, ekf_y, 'g--', label='EKF Y', linewidth=2)
        
        plt.xlabel('Time (s)')
        plt.ylabel('Position (m)')
        plt.title('EKF Estimated Position vs Nav2 Plan')
        plt.grid(True)
        plt.legend()
        
        # Save plot
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        plot_filename = f"ekf_vs_plan_{timestamp}.png"
        plt.savefig(plot_filename, dpi=300)
        self.get_logger().info(f"Saved EKF vs plan plot to {plot_filename}")
        
        if plt.isinteractive():
            plt.show()
        plt.close()


    def publish_goal_marker(self):
        """
        Merged goal marker visualization from both codes
        """
        marker = Marker()
        marker.header.frame_id = 'odom'  # Using 'odom' from code 2 for consistency
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'goal'
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(self.goal[0])
        marker.pose.position.y = float(self.goal[1])
        marker.pose.position.z = 0.1  # Slightly above ground
        marker.pose.orientation.w = 1.0
        
        # Using size and color from code 1 (more visible)
        marker.scale.x = 0.3
        marker.scale.y = 0.3
        marker.scale.z = 0.3
        marker.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)  # Red
        
        # Duration the marker stays visible (0 = forever)
        marker.lifetime = Duration(sec=0)

        self.marker_pub.publish(marker)

    def quaternion_to_yaw(self, q: Quaternion) -> float:
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def yaw_to_quaternion(self, yaw: float) -> Quaternion:
        q = Quaternion()
        q.z = math.sin(yaw / 2.0)
        q.w = math.cos(yaw / 2.0)
        return q

    def normalize_angle(self, angle: float) -> float:
        return math.atan2(math.sin(angle), math.cos(angle))
    
    def predict(self):
        """
        EKF and EIF prediction step based on last_cmd_vel.
        Runs at 10 Hz.
        """
        current_time = self.get_clock().now()
        dt = (current_time - self.last_time).nanoseconds * 1e-9
        self.last_time = current_time
        if dt <= 0.0:
            return

        # Extract controls
        v = self.last_cmd_vel.twist.linear.x
        w = self.last_cmd_vel.twist.angular.z

        # === EKF Prediction ===
        theta = self.ekf_state[2]
        self.ekf_state[0] += v * np.cos(theta) * dt
        self.ekf_state[1] += v * np.sin(theta) * dt
        self.ekf_state[2] += w * dt
        self.ekf_state[3] = v
        self.ekf_state[4] = w

        F = np.eye(5)
        F[0, 2] = -v * np.sin(theta) * dt
        F[0, 3] = np.cos(theta) * dt
        F[1, 2] = v * np.cos(theta) * dt
        F[1, 3] = np.sin(theta) * dt
        F[2, 4] = dt

        self.ekf_covariance = F @ self.ekf_covariance @ F.T + self.Q

        # === EIF Prediction ===
        # Step 1: Recover current EIF mean & covariance
        try:
            eif_cov = np.linalg.inv(self.eif_information_matrix)
        except np.linalg.LinAlgError:
            self.get_logger().warn("EIF covariance matrix is singular. Skipping prediction.")
            return

        eif_mean = eif_cov @ self.eif_information_state
        theta_eif = eif_mean[2]

        # Step 2: Predict new mean using motion model
        x_pred = np.copy(eif_mean)
        x_pred[0] += v * np.cos(theta_eif) * dt
        x_pred[1] += v * np.sin(theta_eif) * dt
        x_pred[2] += w * dt
        x_pred[3] = v
        x_pred[4] = w

        # Step 3: Compute Jacobian F_eif at predicted state
        F_eif = np.eye(5)
        F_eif[0, 2] = -v * np.sin(theta_eif) * dt
        F_eif[0, 3] = np.cos(theta_eif) * dt
        F_eif[1, 2] = v * np.cos(theta_eif) * dt
        F_eif[1, 3] = np.sin(theta_eif) * dt
        F_eif[2, 4] = dt

        # Step 4: Predict new covariance
        P_pred = F_eif @ eif_cov @ F_eif.T + self.Q

        # Step 5: Update information matrix and vector
        try:
            info_mat_pred = np.linalg.inv(P_pred)
        except np.linalg.LinAlgError:
            self.get_logger().warn("Predicted EIF covariance is singular. Skipping prediction.")
            return

        info_vec_pred = info_mat_pred @ x_pred

        self.eif_information_matrix = info_mat_pred
        self.eif_information_state = info_vec_pred

        current_time = self.get_clock().now().to_msg()
        timestamp_sec = current_time.sec + current_time.nanosec * 1e-9
        self.eif_velocities_with_time.append(
            (timestamp_sec, x_pred[3], x_pred[4]))


    def imu_callback(self, msg: Imu):
        """
        Use IMU angular‐velocity (z‐axis) to update EKF and EIF for yaw
        """
        noisy_angular_z = msg.angular_velocity.z + np.random.normal(0, 0.05)
        z = np.array([noisy_angular_z])
        H = np.array([[0, 0, 0, 0, 1]])  # measurement model for ω

        # EKF update for yaw rate
        y = z[0] - H[0] @ self.ekf_state
        S = H[0] @ self.ekf_covariance @ H[0].T + self.R_imu[2, 2]
        K = self.ekf_covariance @ H[0].T / S
        self.ekf_state += K * y
        self.ekf_covariance = (np.eye(5) - np.outer(K, H[0])) @ self.ekf_covariance

        # EIF update for yaw rate
        i = (1.0 / self.R_imu[2, 2]) * (H.T @ H)
        I = (1.0 / self.R_imu[2, 2]) * (H.T @ z)
        self.eif_information_matrix += i
        self.eif_information_state += I
        # ====== EIF state recovery and path update ======
        try:
            eif_cov = np.linalg.inv(self.eif_information_matrix)
            eif_state = eif_cov @ self.eif_information_state

            # Optional: normalize angle
            eif_state[2] = self.normalize_angle(eif_state[2])

            self.eif_positions.append((eif_state[0], eif_state[1]))

            eif_pose = PoseStamped()
            eif_pose.header.frame_id = 'odom'
            eif_pose.header.stamp = self.get_clock().now().to_msg()
            eif_pose.pose.position.x = eif_state[0]
            eif_pose.pose.position.y = eif_state[1]
            eif_pose.pose.orientation = self.yaw_to_quaternion(eif_state[2])
            self.eif_path.poses.append(eif_pose)
            self.path_eif_pub.publish(self.eif_path)
        except np.linalg.LinAlgError:
            self.get_logger().warn("Failed to invert EIF info matrix in imu_callback.")


def main(args=None):
    rclpy.init(args=args)
    node = DualFilterNavigation()
    
    try:
        # Send goal
        node.send_nav2_goal()
        
        # Main loop - runs until goal is completed and robot stops
        last_distance = float('inf')
        stationary_count = 0
        
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            
            # Check if we've reached the goal
            if node.nav2_completed and node.goal_reached:
                # Check if robot has stopped moving
                current_distance = node.last_cmd_vel.twist.linear.x
                if abs(current_distance) < 0.01:  # Nearly stopped
                    stationary_count += 1
                else:
                    stationary_count = 0
                
                # Only proceed if robot has been stationary for 1 second
                if stationary_count >= 10:  # 10 iterations at 0.1s each = 1s
                    node.get_logger().info("Robot has reached goal and stopped - generating plots")
                    node.generate_final_plots()
                    break
                
    except KeyboardInterrupt:
        node.get_logger().info("Shutdown requested")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
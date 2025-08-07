#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Imu
from geometry_msgs.msg import TwistStamped, PoseStamped, Quaternion, Point
from visualization_msgs.msg import Marker
from std_msgs.msg import Header, ColorRGBA
from builtin_interfaces.msg import Duration
import numpy as np
import math
import matplotlib.pyplot as plt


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
        self.goal = np.array([2.0, 3.0])  # Using values from code 1 as default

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

        # ── Publishers ──
        self.cmd_vel_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.filtered_odom_pub = self.create_publisher(Odometry, '/odometry/filtered', 10)
        self.eif_odom_pub = self.create_publisher(Odometry, '/odometry/eif', 10)
        self.marker_pub = self.create_publisher(Marker, '/goal_marker', 1)
        self.path_raw_pub = self.create_publisher(Path, '/path/raw', 10)
        self.path_ekf_pub = self.create_publisher(Path, '/path/ekf', 10)
        self.path_eif_pub = self.create_publisher(Path, '/path/eif', 10)

        # ── Paths for visualization ──
        self.raw_path = Path()
        self.raw_path.header.frame_id = 'odom'
        self.ekf_path = Path()
        self.ekf_path.header.frame_id = 'odom'
        self.eif_path = Path()
        self.eif_path.header.frame_id = 'odom'

        # For plotting
        self.raw_positions = []
        self.ekf_positions = []
        self.eif_positions = []

        # For control & prediction
        self.last_cmd_vel = TwistStamped()
        self.last_time = self.get_clock().now()

        # Timers:
        self.create_timer(0.1, self.predict)            # 10 Hz predict()
        self.create_timer(0.2, self.publish_goal_marker)  # 5 Hz goal marker
        self.create_timer(0.1, self.control_loop)       # 10 Hz control

        # ── Matplotlib live plot ──
        plt.ion()
        self.fig, self.ax = plt.subplots()
        self.raw_line, = self.ax.plot([], [], 'r--', label='Raw Odometry')
        self.ekf_line, = self.ax.plot([], [], 'g-', label='EKF Filtered')
        self.eif_line, = self.ax.plot([], [], 'b-', label='EIF Filtered')
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_title("Trajectory: EKF vs EIF vs Raw Odometry")
        self.ax.grid()
        self.ax.legend()
        self.ax.axis('equal')
        self.create_timer(0.5, self.update_plot)

    # ── Subscriber callbacks ──

    def cmd_vel_callback(self, msg: TwistStamped):
        self.last_cmd_vel = msg

    def odom_callback(self, msg: Odometry):
        """
        1) Add noise to raw odom, append to raw_positions
        2) Perform EKF update with odom measurement
        3) Perform EIF update with odom measurement
        4) Publish EKF‐filtered odom on /odometry/filtered
        5) Publish raw path / path_ekf for RViz
        """
        # 1) Extract raw odometry pose + add artificial noise
        noise_std = [0.1, 0.1, 0.05]
        noisy_x = msg.pose.pose.position.x + np.random.normal(0, noise_std[0])
        noisy_y = msg.pose.pose.position.y + np.random.normal(0, noise_std[1])
        noisy_theta = self.quaternion_to_yaw(msg.pose.pose.orientation) \
                      + np.random.normal(0, noise_std[2])
        self.raw_positions.append((noisy_x, noisy_y))

        # 2) EKF Update with odometry
        z = np.array([noisy_x, noisy_y, noisy_theta])
        H = np.array([[1, 0, 0, 0, 0],
                      [0, 1, 0, 0, 0],
                      [0, 0, 1, 0, 0]])
        y = z - H @ self.ekf_state
        S = H @ self.ekf_covariance @ H.T + self.R_odom
        K = self.ekf_covariance @ H.T @ np.linalg.inv(S)
        self.ekf_state += K @ y
        self.ekf_covariance = (np.eye(5) - K @ H) @ self.ekf_covariance

        # 3) EIF Update with odometry (unchanged)
        i = H.T @ np.linalg.inv(self.R_odom) @ H
        I = H.T @ np.linalg.inv(self.R_odom) @ z
        self.eif_information_matrix += i
        self.eif_information_state += I

        # 4) Publish EKF‐filtered odometry
        self.publish_filtered_odom()

        # 5) Publish raw and EKF path for RViz
        raw_pose = PoseStamped()
        raw_pose.header.frame_id = 'odom'
        raw_pose.header.stamp = self.get_clock().now().to_msg()
        raw_pose.pose.position.x = noisy_x
        raw_pose.pose.position.y = noisy_y
        raw_pose.pose.orientation = self.yaw_to_quaternion(noisy_theta)
        self.raw_path.poses.append(raw_pose)
        self.path_raw_pub.publish(self.raw_path)

        # EKF path update
        self.ekf_positions.append((self.ekf_state[0], self.ekf_state[1]))

        ekf_pose = PoseStamped()
        ekf_pose.header.frame_id = 'odom'
        ekf_pose.header.stamp = self.get_clock().now().to_msg()
        ekf_pose.pose.position.x = self.ekf_state[0]
        ekf_pose.pose.position.y = self.ekf_state[1]
        ekf_pose.pose.orientation = self.yaw_to_quaternion(self.ekf_state[2])
        self.ekf_path.poses.append(ekf_pose)
        self.path_ekf_pub.publish(self.ekf_path)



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
            self.get_logger().warn("Failed to invert EIF info matrix in odom_callback.")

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

    def amcl_callback(self, msg: Odometry):
        """
        Fuse map‐based pose from AMCL (or any localization node)
        as a measurement into the EKF.
        """
        # 1) Extract AMCL pose measurement (x_map, y_map, θ_map)
        x_map = msg.pose.pose.position.x
        y_map = msg.pose.pose.position.y
        theta_map = self.quaternion_to_yaw(msg.pose.pose.orientation)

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
        self.eif_positions.append((eif_state[0], eif_state[1]))

        eif_pose = PoseStamped()
        eif_pose.header = msg.header
        eif_pose.pose.position.x = eif_state[0]
        eif_pose.pose.position.y = eif_state[1]
        eif_pose.pose.orientation = self.yaw_to_quaternion(eif_state[2])
        self.eif_path.poses.append(eif_pose)
        self.path_eif_pub.publish(self.eif_path)

        # 5) Publish updated EKF‐filtered odometry again
        self.publish_filtered_odom()

        # 6) Record map‐corrected EKF pose for plotting
        self.ekf_positions.append((self.ekf_state[0], self.ekf_state[1]))
        ekf_pose = PoseStamped()
        ekf_pose.header = msg.header
        ekf_pose.pose = msg.pose.pose
        self.ekf_path.poses.append(ekf_pose)
        self.path_ekf_pub.publish(self.ekf_path)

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

    def control_loop(self):
        # Current position from EKF
        x, y, theta = self.ekf_state[0:3]

        # Compute distance to goal
        distance = np.linalg.norm(self.goal - np.array([x, y]))

        # Stop robot if close to goal
        if distance < 0.1:
            stop_cmd = TwistStamped()
            stop_cmd.header.stamp = self.get_clock().now().to_msg()
            stop_cmd.twist.linear.x = 0.0
            stop_cmd.twist.angular.z = 0.0
            self.cmd_vel_pub.publish(stop_cmd)
            return  # Exit control loop early

        # Otherwise, compute control commands to move toward the goal
        angle_to_goal = math.atan2(self.goal[1] - y, self.goal[0] - x)
        angle_error = self.normalize_angle(angle_to_goal - theta)

        # Simple proportional controller
        linear_speed = 0.2 * distance
        angular_speed = 1.0 * angle_error

        # Clamp speeds
        linear_speed = max(min(linear_speed, 0.5), -0.5)
        angular_speed = max(min(angular_speed, 1.0), -1.0)

        # Publish Twist command
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.twist.linear.x = linear_speed
        cmd.twist.angular.z = angular_speed
        self.cmd_vel_pub.publish(cmd)

    def publish_filtered_odom(self):
        """
        Publish the EKF's current state as nav_msgs/Odometry on /odometry/filtered
        """
        ekf_msg = Odometry()
        ekf_msg.header.stamp = self.get_clock().now().to_msg()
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

    def update_plot(self):
        """
        Live‐update Matplotlib plot of raw, EKF, and EIF trajectories.
        """
        if not self.raw_positions or not self.ekf_positions or not self.eif_positions:
            return
        raw = np.array(self.raw_positions)
        ekf = np.array(self.ekf_positions)
        eif = np.array(self.eif_positions)

        self.raw_line.set_data(raw[:, 0], raw[:, 1])
        self.ekf_line.set_data(ekf[:, 0], ekf[:, 1])
        self.eif_line.set_data(eif[:, 0], eif[:, 1])

        # Re‐scale axes
        all_x = np.concatenate([raw[:, 0], ekf[:, 0], eif[:, 0]])
        all_y = np.concatenate([raw[:, 1], ekf[:, 1], eif[:, 1]])
        margin = 0.5
        self.ax.set_xlim(all_x.min() - margin, all_x.max() + margin)
        self.ax.set_ylim(all_y.min() - margin, all_y.max() + margin)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        plt.pause(0.001)


def main(args=None):
    rclpy.init(args=args)
    node = DualFilterNavigation()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("Shutting down…")
    finally:
        # After shutdown, plot final trajectories and error comparison
        raw = np.array(node.raw_positions)
        ekf = np.array(node.ekf_positions)
        eif = np.array(node.eif_positions)

        if raw.size and ekf.size and eif.size:
            plt.figure()
            plt.plot(raw[:, 0], raw[:, 1], 'r--', label='Raw Odometry')
            plt.plot(ekf[:, 0], ekf[:, 1], 'g-', label='EKF Filtered')
            plt.plot(eif[:, 0], eif[:, 1], 'b-', label='EIF Filtered')
            plt.xlabel("X")
            plt.ylabel("Y")
            plt.title("Trajectory: EKF vs EIF vs Raw Odometry")
            plt.grid()
            plt.legend()
            plt.axis('equal')
            plt.savefig("filter_trajectory_comparison.png")
            plt.show()

            ekf_errors = np.linalg.norm(raw - ekf, axis=1)
            eif_errors = np.linalg.norm(raw - eif, axis=1)
            plt.figure()
            plt.plot(ekf_errors, 'g-', label='EKF Position Error (m)')
            plt.plot(eif_errors, 'b-', label='EIF Position Error (m)')
            plt.xlabel("Timestep")
            plt.ylabel("Error")
            plt.title("Filter Error Comparison Over Time")
            plt.grid()
            plt.legend()
            plt.savefig("filter_error_comparison.png")
            plt.show()

        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
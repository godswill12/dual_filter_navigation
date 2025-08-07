#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, LaserScan
from geometry_msgs.msg import TwistStamped
import numpy as np
from math import sin, cos

class EnhancedEKF(Node):
    def __init__(self):
        super().__init__('enhanced_ekf')
        
        # Initialize state (x, y, theta, v, w)
        self.state = np.zeros(5)
        self.covariance = np.eye(5) * 0.1
        
        # Process noise (tuned for better obstacle navigation)
        self.Q = np.diag([0.05, 0.05, 0.02, 0.01, 0.01])
        
        # Measurement noise
        self.R_odom = np.diag([0.1, 0.1, 0.05])
        self.R_imu = np.diag([0.05, 0.05, 0.01])
        self.R_laser = np.diag([0.1, 0.1])  # For laser-based updates
        
        # Subscribers
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.imu_sub = self.create_subscription(Imu, '/imu', self.imu_callback, 10)
        self.laser_sub = self.create_subscription(LaserScan, '/scan', self.laser_callback, 10)
        self.cmd_vel_sub = self.create_subscription(TwistStamped, '/cmd_vel', self.cmd_vel_callback, 10)
        
        # Publishers
        self.filtered_odom_pub = self.create_publisher(Odometry, '/odometry/filtered', 10)
        self.cmd_vel_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        
        # Timer for prediction step
        self.timer = self.create_timer(0.1, self.predict)
        self.last_time = self.get_clock().now()
        self.last_cmd_vel = TwistStamped()
        self.laser_data = None

    def cmd_vel_callback(self, msg):
        self.last_cmd_vel = msg
        
    def laser_callback(self, msg):
        self.laser_data = msg.ranges
        self.laser_angles = np.linspace(msg.angle_min, msg.angle_max, len(msg.ranges))
        
    def odom_callback(self, msg):
        # Measurement from odometry (x, y, theta)
        z = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            self.quaternion_to_yaw(msg.pose.pose.orientation)
        ])
        
        # Update step for odometry
        H = np.array([
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0]
        ])
        
        # Corrected matrix multiplication
        y = z - H @ self.state  # Now using full state vector (5 elements)
        S = H @ self.covariance @ H.T + self.R_odom
        K = self.covariance @ H.T @ np.linalg.inv(S)
        
        self.state = self.state + K @ y
        self.covariance = (np.eye(5) - K @ H) @ self.covariance
        
        self.publish_filtered_odom()
        
    def imu_callback(self, msg):
        # Measurement from IMU (angular velocity)
        z = np.array([
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z
        ])
        
        # Update step for IMU
        H = np.array([
            [0, 0, 0, 0, 1],  # Only measuring angular velocity
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0]
        ])
        
        y = z[2] - H[0] @ self.state
        S = H[0] @ self.covariance @ H[0].T + self.R_imu[0,0]
        K = self.covariance @ H[0].T / S
        
        self.state = self.state + K * y
        self.covariance = (np.eye(5) - np.outer(K, H[0])) @ self.covariance
        
    def predict(self):
        current_time = self.get_clock().now()
        dt = (current_time - self.last_time).nanoseconds * 1e-9
        self.last_time = current_time
        
        if dt <= 0:
            return
            
        # State transition matrix
        theta = self.state[2]
        v = self.last_cmd_vel.twist.linear.x

        w = self.last_cmd_vel.twist.angular.z

        
        # Simple motion model for differential drive robot
        F = np.eye(5)
        F[0, 2] = -v * np.sin(theta) * dt
        F[0, 3] = np.cos(theta) * dt
        F[1, 2] = v * np.cos(theta) * dt
        F[1, 3] = np.sin(theta) * dt
        F[2, 4] = dt
        
        # Prediction step
        self.state[0] += v * np.cos(theta) * dt
        self.state[1] += v * np.sin(theta) * dt
        self.state[2] += w * dt
        self.state[3] = v  # Update velocity state
        self.state[4] = w  # Update angular velocity state
        
        self.covariance = F @ self.covariance @ F.T + self.Q

        
    def publish_filtered_odom(self):
        msg = Odometry()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_footprint'
        
        msg.pose.pose.position.x = self.state[0]
        msg.pose.pose.position.y = self.state[1]
        msg.pose.pose.orientation = self.yaw_to_quaternion(self.state[2])
        
        # Convert covariance matrix to row-major format
        msg.pose.covariance = [0.0] * 36
        msg.pose.covariance[0] = self.covariance[0,0]  # x variance
        msg.pose.covariance[7] = self.covariance[1,1]   # y variance
        msg.pose.covariance[35] = self.covariance[2,2]  # yaw variance
        
        msg.twist.twist.linear.x = self.state[3]
        msg.twist.twist.angular.z = self.state[4]
        
        self.filtered_odom_pub.publish(msg)
        
    def quaternion_to_yaw(self, q):
        # Convert quaternion to yaw angle
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        return np.arctan2(siny_cosp, cosy_cosp)
        
    def yaw_to_quaternion(self, yaw):
        from geometry_msgs.msg import Quaternion
        q = Quaternion()
        q.x = 0.0
        q.y = 0.0
        q.z = np.sin(yaw / 2)
        q.w = np.cos(yaw / 2)
        return q

def main(args=None):
    rclpy.init(args=args)
    node = EnhancedEKF()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
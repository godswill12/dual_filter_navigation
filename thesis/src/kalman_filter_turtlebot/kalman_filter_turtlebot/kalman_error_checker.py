#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
import numpy as np

class KalmanErrorChecker(Node):
    def __init__(self):
        super().__init__('kalman_error_checker')
        self.gt_sub = self.create_subscription(Odometry, '/ground_truth_odom', self.gt_callback, 10)
        self.kf_sub = self.create_subscription(Odometry, '/odometry/filtered', self.kf_callback, 10)

        self.gt_pose = None
        self.kf_pose = None

        self.timer = self.create_timer(0.5, self.compute_error)

    def gt_callback(self, msg):
        self.gt_pose = msg.pose.pose

    def kf_callback(self, msg):
        self.kf_pose = msg.pose.pose

    def compute_error(self):
        if self.gt_pose and self.kf_pose:
            gt = np.array([self.gt_pose.position.x, self.gt_pose.position.y])
            kf = np.array([self.kf_pose.position.x, self.kf_pose.position.y])
            error = np.linalg.norm(gt - kf)
            self.get_logger().info(f'Kalman Positional Error: {error:.3f} m')

def main(args=None):
    rclpy.init(args=args)
    node = KalmanErrorChecker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

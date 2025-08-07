#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import LaserScan
import numpy as np
import random

class RandomController(Node):
    def __init__(self):
        super().__init__('random_controller')
        self.publisher = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.laser_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10)
        
        # Configuration parameters
        self.obstacle_distance_threshold = 0.6  # meters
        self.safe_distance = 1.0  # meters
        self.max_linear_speed = 0.25  # m/s
        self.max_angular_speed = 0.4  # rad/s
        self.min_move_duration = 3.0  # seconds
        self.scan_data = None
        self.last_decision_time = self.get_clock().now()
        self.current_linear = 0.2
        self.current_angular = 0.0

    def scan_callback(self, msg):
        self.scan_data = msg.ranges

    def move_robot(self):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'

        if self.scan_data is None:
            return

        current_time = self.get_clock().now()
        elapsed = (current_time - self.last_decision_time).nanoseconds * 1e-9

        # Only make new decisions after minimum move duration
        if elapsed < self.min_move_duration:
            msg.twist.linear.x = self.current_linear
            msg.twist.angular.z = self.current_angular
            self.publisher.publish(msg)
            return

        # Reset decision timer
        self.last_decision_time = current_time

        # Analyze scan data
        front_scan = self.scan_data[:30] + self.scan_data[-30:]
        min_front_distance = min(front_scan)
        
        if min_front_distance < self.obstacle_distance_threshold:
            # Obstacle detected - choose best turn direction
            right_scan = self.scan_data[:90]
            left_scan = self.scan_data[-90:]
            
            if min(left_scan) > min(right_scan):
                # More space on left - turn left
                self.current_angular = self.max_angular_speed
                self.current_linear = self.max_linear_speed * 0.3
            else:
                # More space on right - turn right
                self.current_angular = -self.max_angular_speed
                self.current_linear = self.max_linear_speed * 0.3
        else:
            # Free space - random exploration
            if random.random() < 0.3:  # 30% chance to change direction
                if random.random() < 0.5:
                    # Gentle turn
                    self.current_angular = (random.random() - 0.5) * self.max_angular_speed * 0.5
                else:
                    # Straight
                    self.current_angular = 0.0
                    
            self.current_linear = self.max_linear_speed * (0.7 + 0.3 * random.random())

        msg.twist.linear.x = self.current_linear
        msg.twist.angular.z = self.current_angular
        self.publisher.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = RandomController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Pose, Twist

class GroundTruthOdomPublisher(Node):
    def __init__(self):
        super().__init__('ground_truth_odom_publisher')
        self.sub = self.create_subscription(ModelStates, '/gazebo/model_states', self.model_states_callback, 10)
        self.pub = self.create_publisher(Odometry, '/ground_truth_odom', 10)
        self.robot_name = 'turtlebot3_burger'
        print("✅ GroundTruthPublisher node started")
        self.get_logger().info("✅ GroundTruthPublisher node initialized")

    def model_states_callback(self, msg):
        print("✅ GroundTruthPublisher 1")
        self.get_logger().info("✅ GroundTruthPublisher node 1")
        if self.robot_name in msg.name:
            print("✅ GroundTruthPublisher 2")
            self.get_logger().info("✅ GroundTruthPublisher node 1")
            idx = msg.name.index(self.robot_name)
            pose = msg.pose[idx]
            twist = msg.twist[idx]

            odom_msg = Odometry()
            odom_msg.header.stamp = self.get_clock().now().to_msg()
            odom_msg.header.frame_id = 'odom'
            odom_msg.child_frame_id = 'base_footprint'
            odom_msg.pose.pose = pose
            odom_msg.twist.twist = twist

            self.pub.publish(odom_msg)

def main(args=None):
    rclpy.init(args=args)
    node = GroundTruthOdomPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

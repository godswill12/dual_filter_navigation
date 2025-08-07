# import rclpy
# from rclpy.node import Node
# from geometry_msgs.msg import PoseWithCovarianceStamped

# class InitialPosePublisher(Node):
#     def __init__(self):
#         super().__init__('initial_pose_publisher')
#         self.publisher = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
#         self.timer = self.create_timer(1.0, self.publish_initial_pose)
#         self.counter = 0

#     def publish_initial_pose(self):
#         if self.counter >= 5:
#             self.get_logger().info('Initial pose published.')
#             rclpy.shutdown()
#             return

#         msg = PoseWithCovarianceStamped()
#         msg.header.frame_id = 'map'
#         msg.header.stamp = self.get_clock().now().to_msg()

#         msg.pose.pose.position.x = 0.0
#         msg.pose.pose.position.y = 0.0
#         msg.pose.pose.orientation.w = 1.0

#         msg.pose.covariance = [0.25, 0, 0, 0, 0, 0,
#                                0, 0.25, 0, 0, 0, 0,
#                                0, 0, 0.25, 0, 0, 0,
#                                0, 0, 0, 0.0685, 0, 0,
#                                0, 0, 0, 0, 0.0685, 0,
#                                0, 0, 0, 0, 0, 0.0685]

#         self.publisher.publish(msg)
#         self.get_logger().info('Published initial pose.')
#         self.counter += 1

# def main():
#     rclpy.init()
#     node = InitialPosePublisher()
#     rclpy.spin(node)

# if __name__ == '__main__':
#     main()




import rclpy
import math
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped, Pose
from nav_msgs.msg import Odometry
from tf2_ros import Buffer, TransformListener
from rclpy.duration import Duration

class InitialPosePublisher(Node):
    def __init__(self):
        super().__init__('initial_pose_publisher')
        self.publisher = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        
        # Create TF buffer and listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        # Try multiple methods to get initial pose
        self.initial_pose = None
        self.odom_sub = None
        self.timer = self.create_timer(1.0, self.publish_initial_pose)
        self.attempts = 0
        self.max_attempts = 5
        self.shutdown_requested = False

    def get_initial_pose(self):
        """Try multiple methods to get the robot's actual starting position"""
        # Method 1: Try to get transform from odom to base_footprint
        try:
            transform = self.tf_buffer.lookup_transform(
                'odom',
                'base_footprint',
                rclpy.time.Time(),
                timeout=Duration(seconds=1.0))
            
            self.initial_pose = Pose()
            self.initial_pose.position.x = transform.transform.translation.x
            self.initial_pose.position.y = transform.transform.translation.y
            self.initial_pose.position.z = transform.transform.translation.z
            self.initial_pose.orientation = transform.transform.rotation
            self.get_logger().info("Got initial pose from TF (odom→base_footprint)")
            return True
        except Exception as e:
            self.get_logger().warn(f"Could not get transform from TF: {str(e)}")

        # Method 2: Subscribe to /odom
        if self.odom_sub is None:
            self.odom_sub = self.create_subscription(
                Odometry,
                '/odom',
                self.odom_callback,
                10)
            self.get_logger().info("Attempting to get pose from /odom")
        return False

    def odom_callback(self, msg):
        """Fallback method using odometry"""
        if self.initial_pose is None:
            self.initial_pose = msg.pose.pose
            self.get_logger().info("Got initial pose from odometry")

    def publish_initial_pose(self):
        if self.shutdown_requested:
            return

        self.attempts += 1
        
        if self.initial_pose is None:
            if not self.get_initial_pose():
                if self.attempts >= self.max_attempts:
                    self.get_logger().error("Failed to get initial pose after multiple attempts")
                    self.shutdown_requested = True
                    self.timer.cancel()
                    rclpy.shutdown()
                return

        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose = self.initial_pose

        # Set reasonable covariance
        msg.pose.covariance = [
            0.25, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.25, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0685
        ]

        self.publisher.publish(msg)
        self.get_logger().info(
            f"Published initial pose: "
            f"x={self.initial_pose.position.x:.2f}, "
            f"y={self.initial_pose.position.y:.2f}, "
            f"theta={self.get_yaw_from_pose(self.initial_pose):.2f} rad"
        )
        self.shutdown_requested = True
        self.timer.cancel()
        rclpy.shutdown()

    def get_yaw_from_pose(self, pose):
        """Extract yaw angle from pose quaternion"""
        q = pose.orientation
        return math.atan2(2.0*(q.w*q.z + q.x*q.y), 1.0 - 2.0*(q.y*q.y + q.z*q.z))

def main():
    rclpy.init()
    node = InitialPosePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
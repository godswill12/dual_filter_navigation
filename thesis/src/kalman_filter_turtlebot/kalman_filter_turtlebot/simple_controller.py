#!/usr/bin/env python3

# import rclpy
# from rclpy.node import Node
# from geometry_msgs.msg import TwistStamped
# import math

# class SimpleController(Node):
#     def __init__(self):
#         super().__init__('simple_controller')
#         self.publisher = self.create_publisher(TwistStamped, '/cmd_vel', 10)
#         self.timer = self.create_timer(0.1, self.move_robot)
#         self.start_time = self.get_clock().now()
        
#     def move_robot(self):
#         msg = TwistStamped()
#         msg.header.stamp = self.get_clock().now().to_msg()
#         msg.header.frame_id = 'base_link'  # or use '' if frame isn't critical

#         current_time = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9

#         # Simple square pattern
       
#         msg.twist.linear.x = 0.1
#         msg.twist.angular.z = 0.0
        

#         self.publisher.publish(msg)

# def main(args=None):
#     rclpy.init(args=args)
#     node = SimpleController()
#     rclpy.spin(node)
#     node.destroy_node()
#     rclpy.shutdown()

# if __name__ == '__main__':
#     main()




import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose2D
from tf_transformations import euler_from_quaternion
from visualization_msgs.msg import Marker
from std_msgs.msg import Header, ColorRGBA
import math
import random
import matplotlib.pyplot as plt
import threading
from matplotlib.animation import FuncAnimation

class SimpleController(Node):
    def __init__(self):
        super().__init__('simple_controller')
        self.publisher = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.marker_pub = self.create_publisher(Marker, '/visualization_marker', 10)
        self.subscription = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.timer = self.create_timer(0.1, self.move_robot)
        self.current_pose = Pose2D()

        # Random goal
        rand_x = random.uniform(-7.5, 7.5)
        rand_y = random.uniform(-7.5, 7.5)
        self.goal = Pose2D(x=rand_x, y=rand_y, theta=0.0)

        # Angular PID terms
        self.kp_ang = 1.5
        self.ki_ang = 0.0
        self.kd_ang = 0.3
        self.prev_ang_err = 0.0
        self.int_ang_err = 0.0

        # Linear PID terms
        self.kp_lin = 0.5
        self.ki_lin = 0.0
        self.kd_lin = 0.1
        self.prev_lin_err = 0.0
        self.int_lin_err = 0.0

        # PID Metrics for live plotting
        self.start_time = self.get_clock().now().nanoseconds / 1e9
        self.time_data = []
        self.distance_data = []
        self.linear_x_data = []
        self.angle_error_data = []
        self.angular_z_data = []

        # Start live plotting in a thread
        threading.Thread(target=self.start_plotting, daemon=True).start()

    def publish_goal_marker(self):
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = "goal_marker"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = self.goal.x
        marker.pose.position.y = self.goal.y
        marker.pose.position.z = 0.1
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.2
        marker.scale.y = 0.2
        marker.scale.z = 0.2
        marker.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
        marker.lifetime.sec = 0
        self.marker_pub.publish(marker)

    def move_robot(self):
        self.publish_goal_marker()

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'

        dx = self.goal.x - self.current_pose.x
        dy = self.goal.y - self.current_pose.y
        distance = math.hypot(dx, dy)

        angle_to_goal = math.atan2(dy, dx)
        angle_error = math.atan2(math.sin(angle_to_goal - self.current_pose.theta),
                                 math.cos(angle_to_goal - self.current_pose.theta))

        current_time = self.get_clock().now().nanoseconds / 1e9 - self.start_time

        # Phase 1: Orientation Correction
        if abs(angle_error) > 0.1:
            self.int_ang_err += angle_error
            derivative = angle_error - self.prev_ang_err
            ang_output = (
                self.kp_ang * angle_error +
                self.ki_ang * self.int_ang_err +
                self.kd_ang * derivative
            )
            msg.twist.angular.z = max(min(ang_output, 1.5), -1.5)
            msg.twist.linear.x = 0.0
            self.prev_ang_err = angle_error

            # Log for plotting
            self.time_data.append(current_time)
            self.angle_error_data.append(angle_error)
            self.angular_z_data.append(msg.twist.angular.z)
            self.distance_data.append(distance)
            self.linear_x_data.append(0.0)

        # Phase 2: Linear Movement
        elif distance > 0.05:
            self.int_lin_err += distance
            derivative = distance - self.prev_lin_err
            lin_output = (
                self.kp_lin * distance +
                self.ki_lin * self.int_lin_err +
                self.kd_lin * derivative
            )
            msg.twist.linear.x = max(min(lin_output, 0.5), 0.0)
            msg.twist.angular.z = 0.0
            self.prev_lin_err = distance

            self.time_data.append(current_time)
            self.angle_error_data.append(angle_error)
            self.angular_z_data.append(0.0)
            self.distance_data.append(distance)
            self.linear_x_data.append(msg.twist.linear.x)

        else:
            msg.twist.linear.x = 0.0
            msg.twist.angular.z = 0.0

        self.publisher.publish(msg)

    def odom_callback(self, msg):
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        self.current_pose.x = position.x
        self.current_pose.y = position.y
        q = (orientation.x, orientation.y, orientation.z, orientation.w)
        _, _, yaw = euler_from_quaternion(q)
        self.current_pose.theta = yaw

    def start_plotting(self):
        plt.ion()
        fig, axs = plt.subplots(2, 1, figsize=(10, 6))

        def update_plot(_):
            if len(self.time_data) < 2:
                return
            axs[0].clear()
            axs[1].clear()

            axs[0].plot(self.time_data, self.distance_data, label='Distance')
            axs[0].plot(self.time_data, self.linear_x_data, label='Linear Velocity')
            axs[0].set_title("Linear PID")
            axs[0].legend()
            axs[0].grid(True)

            axs[1].plot(self.time_data, self.angle_error_data, label='Angle Error')
            axs[1].plot(self.time_data, self.angular_z_data, label='Angular Velocity')
            axs[1].set_title("Angular PID")
            axs[1].legend()
            axs[1].grid(True)
            axs[1].set_xlabel("Time (s)")

            plt.tight_layout()

        ani = FuncAnimation(fig, update_plot, interval=200)
        plt.show(block=True)

def main(args=None):
    rclpy.init(args=args)
    node = SimpleController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()






# #!/usr/bin/env python3
# import rclpy
# from rclpy.node import Node
# from geometry_msgs.msg import TwistStamped
# from nav_msgs.msg import Odometry
# from geometry_msgs.msg import Pose2D
# from tf_transformations import euler_from_quaternion
# from visualization_msgs.msg import Marker
# from std_msgs.msg import ColorRGBA
# from sensor_msgs.msg import LaserScan
# import math
# import random
# import matplotlib.pyplot as plt
# import threading
# from matplotlib.animation import FuncAnimation


# class SimpleController(Node):
#     def __init__(self):
#         super().__init__('simple_controller')
#         self.publisher = self.create_publisher(TwistStamped, '/cmd_vel', 10)
#         self.marker_pub = self.create_publisher(Marker, '/visualization_marker', 10)
#         self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
#         self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

#         self.timer = self.create_timer(0.1, self.move_robot)
#         self.current_pose = Pose2D()

#         # Goal generation
#         rand_x = random.uniform(-1.5, 7.5)
#         rand_y = random.uniform(-1.5, 7.5)
#         self.goal = Pose2D(x=rand_x, y=rand_y, theta=0.0)

#         # PID gains
#         self.kp_ang = 1.5
#         self.ki_ang = 0.0
#         self.kd_ang = 0.3
#         self.prev_ang_err = 0.0
#         self.int_ang_err = 0.0

#         self.kp_lin = 0.5
#         self.ki_lin = 0.0
#         self.kd_lin = 0.1
#         self.prev_lin_err = 0.0
#         self.int_lin_err = 0.0

#         # Obstacle avoidance
#         self.obstacle_detected = False
#         self.collision_threshold = 0.5

#         # Metrics for plotting
#         self.start_time = self.get_clock().now().nanoseconds / 1e9
#         self.time_data = []
#         self.distance_data = []
#         self.linear_x_data = []
#         self.angle_error_data = []
#         self.angular_z_data = []

#         threading.Thread(target=self.start_plotting, daemon=True).start()

#     def scan_callback(self, msg):
#         center_index = len(msg.ranges) // 2
#         front_ranges = msg.ranges[center_index - 30:center_index + 30]

#         valid = [
#             (i - 30, r) for i, r in enumerate(front_ranges)
#             if not math.isnan(r) and not math.isinf(r)
#         ]
        
#         if valid:
#             min_angle, min_distance = min(valid, key=lambda x: x[1])
#             self.get_logger().info(f"Obstacle detected at {min_distance:.2f} m, angle offset: {min_angle}°")
#             self.obstacle_detected = min_distance < self.collision_threshold
#         else:
#             self.obstacle_detected = False

#     def publish_goal_marker(self):
#         marker = Marker()
#         marker.header.frame_id = "odom"
#         marker.header.stamp = self.get_clock().now().to_msg()
#         marker.ns = "goal_marker"
#         marker.id = 0
#         marker.type = Marker.SPHERE
#         marker.action = Marker.ADD
#         marker.pose.position.x = self.goal.x
#         marker.pose.position.y = self.goal.y
#         marker.pose.position.z = 0.1
#         marker.pose.orientation.w = 1.0
#         marker.scale.x = 0.2
#         marker.scale.y = 0.2
#         marker.scale.z = 0.2
#         marker.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
#         self.marker_pub.publish(marker)

#     def move_robot(self):
#         self.publish_goal_marker()

#         msg = TwistStamped()
#         msg.header.stamp = self.get_clock().now().to_msg()
#         msg.header.frame_id = 'base_link'

#         # Stop if obstacle detected
#         if self.obstacle_detected:
#             msg.twist.linear.x = 0.0
#             msg.twist.angular.z = 0.0
#             self.publisher.publish(msg)
#             self.get_logger().warn("Obstacle detected! Robot stopped.")
#             return

#         dx = self.goal.x - self.current_pose.x
#         dy = self.goal.y - self.current_pose.y
#         distance = math.hypot(dx, dy)
#         angle_to_goal = math.atan2(dy, dx)
#         angle_error = math.atan2(math.sin(angle_to_goal - self.current_pose.theta),
#                                  math.cos(angle_to_goal - self.current_pose.theta))

#         current_time = self.get_clock().now().nanoseconds / 1e9 - self.start_time

#         # Phase 1: Angular Correction
#         if abs(angle_error) > 0.1:
#             self.int_ang_err += angle_error
#             derivative = angle_error - self.prev_ang_err
#             ang_output = (
#                 self.kp_ang * angle_error +
#                 self.ki_ang * self.int_ang_err +
#                 self.kd_ang * derivative
#             )
#             msg.twist.angular.z = max(min(ang_output, 1.5), -1.5)
#             msg.twist.linear.x = 0.0
#             self.prev_ang_err = angle_error

#         # Phase 2: Linear Movement
#         elif distance > 0.05:
#             self.int_lin_err += distance
#             derivative = distance - self.prev_lin_err
#             lin_output = (
#                 self.kp_lin * distance +
#                 self.ki_lin * self.int_lin_err +
#                 self.kd_lin * derivative
#             )
#             msg.twist.linear.x = max(min(lin_output, 0.5), 0.0)
#             msg.twist.angular.z = 0.0
#             self.prev_lin_err = distance

#         # At goal
#         else:
#             msg.twist.linear.x = 0.0
#             msg.twist.angular.z = 0.0

#         # Plotting data
#         self.time_data.append(current_time)
#         self.distance_data.append(distance)
#         self.linear_x_data.append(msg.twist.linear.x)
#         self.angle_error_data.append(angle_error)
#         self.angular_z_data.append(msg.twist.angular.z)

#         self.publisher.publish(msg)

#     def odom_callback(self, msg):
#         position = msg.pose.pose.position
#         orientation = msg.pose.pose.orientation
#         self.current_pose.x = position.x
#         self.current_pose.y = position.y
#         q = (orientation.x, orientation.y, orientation.z, orientation.w)
#         _, _, yaw = euler_from_quaternion(q)
#         self.current_pose.theta = yaw

#     def start_plotting(self):
#         plt.ion()
#         fig, axs = plt.subplots(2, 1, figsize=(10, 6))

#         def update_plot(_):
#             if len(self.time_data) < 2:
#                 return
#             axs[0].clear()
#             axs[1].clear()

#             axs[0].plot(self.time_data, self.distance_data, label='Distance')
#             axs[0].plot(self.time_data, self.linear_x_data, label='Linear Velocity')
#             axs[0].set_title("Linear PID")
#             axs[0].legend()
#             axs[0].grid(True)

#             axs[1].plot(self.time_data, self.angle_error_data, label='Angle Error')
#             axs[1].plot(self.time_data, self.angular_z_data, label='Angular Velocity')
#             axs[1].set_title("Angular PID")
#             axs[1].legend()
#             axs[1].grid(True)
#             axs[1].set_xlabel("Time (s)")

#             plt.tight_layout()

#         FuncAnimation(fig, update_plot, interval=200)
#         plt.show(block=True)


# def main(args=None):
#     rclpy.init(args=args)
#     node = SimpleController()
#     rclpy.spin(node)
#     node.destroy_node()
#     rclpy.shutdown()


# if __name__ == '__main__':
#     main()




# OBSATCLE AVOIDANCE



# #!/usr/bin/env python3
# import rclpy
# from rclpy.node import Node
# from geometry_msgs.msg import TwistStamped
# from sensor_msgs.msg import LaserScan
# import math

# class TurtleBotSmartMover(Node):
#     def __init__(self):
#         super().__init__('turtlebot_smart_mover')
        
#         # Publisher for velocity commands
#         self.cmd_vel_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        
#         # Subscriber to laser scan
#         self.scan_sub = self.create_subscription(
#             LaserScan,
#             '/scan',
#             self.scan_callback,
#             10)
        
#         # Control parameters
#         self.linear_speed = 0.15  # Reduced speed for better control
#         self.angular_speed = 0.3
#         self.min_front_distance = 0.6  # meters
#         self.min_side_distance = 0.4   # meters
#         self.front_angle_width = 40    # degrees (±40° from front)
#         self.side_angle_width = 20     # degrees for side detection
        
#         # State variables
#         self.current_cmd = TwistStamped()
#         self.current_cmd.header.frame_id = 'base_link'
#         self.obstacle_detected = False
#         self.turn_direction = 1  # 1 for left, -1 for right
        
#         # Create a timer to publish commands at 10Hz
#         self.timer = self.create_timer(0.1, self.publish_cmd_vel)
        
#     def scan_callback(self, msg):
#         # Convert angles to indices
#         def angle_to_index(angle):
#             return int((angle - msg.angle_min) / msg.angle_increment)
        
#         # Front sector (±40°)
#         front_start = angle_to_index(-math.radians(self.front_angle_width))
#         front_end = angle_to_index(math.radians(self.front_angle_width))
#         front_ranges = msg.ranges[front_start:front_end]
        
#         # Right side sector (20° width)
#         right_start = angle_to_index(-math.radians(90 + self.side_angle_width))
#         right_end = angle_to_index(-math.radians(90 - self.side_angle_width))
#         right_ranges = msg.ranges[right_start:right_end]
        
#         # Left side sector (20° width)
#         left_start = angle_to_index(math.radians(90 - self.side_angle_width))
#         left_end = angle_to_index(math.radians(90 + self.side_angle_width))
#         left_ranges = msg.ranges[left_start:left_end]
        
#         # Filter valid ranges
#         def get_valid_ranges(ranges):
#             return [r for r in ranges if msg.range_min < r < msg.range_max]
        
#         front_valid = get_valid_ranges(front_ranges)
#         right_valid = get_valid_ranges(right_ranges)
#         left_valid = get_valid_ranges(left_ranges)
        
#         # Determine closest distances
#         front_min = min(front_valid) if front_valid else float('inf')
#         right_min = min(right_valid) if right_valid else float('inf')
#         left_min = min(left_valid) if left_valid else float('inf')
        
#         # Decision making
#         if front_min < self.min_front_distance:
#             # Front obstacle detected - turn
#             self.obstacle_detected = True
#             # Choose turn direction based on side distances
#             if right_min < left_min:
#                 self.turn_direction = 1  # turn left
#             else:
#                 self.turn_direction = -1  # turn right
#         elif right_min < self.min_side_distance:
#             # Right side too close - steer left
#             self.obstacle_detected = True
#             self.turn_direction = 1
#         elif left_min < self.min_side_distance:
#             # Left side too close - steer right
#             self.obstacle_detected = True
#             self.turn_direction = -1
#         else:
#             # No obstacles - move forward
#             self.obstacle_detected = False
    
#     def publish_cmd_vel(self):
#         # Update timestamp
#         now = self.get_clock().now()
#         self.current_cmd.header.stamp = now.to_msg()
        
#         if self.obstacle_detected:
#             # Turn with some forward motion to avoid getting stuck
#             self.current_cmd.twist.linear.x = self.linear_speed * 0.3  # Reduced forward while turning
#             self.current_cmd.twist.angular.z = self.angular_speed * self.turn_direction
#             self.get_logger().info("Avoiding obstacle", throttle_duration_sec=1.0)
#         else:
#             # Move forward
#             self.current_cmd.twist.linear.x = self.linear_speed
#             self.current_cmd.twist.angular.z = 0.0
        
#         self.cmd_vel_pub.publish(self.current_cmd)

# def main(args=None):
#     rclpy.init(args=args)
#     mover = TurtleBotSmartMover()
    
#     try:
#         rclpy.spin(mover)
#     except KeyboardInterrupt:
#         # Send stop command before exiting
#         stop_cmd = TwistStamped()
#         stop_cmd.header.frame_id = 'base_link'
#         stop_cmd.header.stamp = mover.get_clock().now().to_msg()
#         mover.cmd_vel_pub.publish(stop_cmd)
#         mover.get_logger().info("Shutting down - sent stop command")
    
#     mover.destroy_node()
#     rclpy.shutdown()

# if __name__ == '__main__':
#     main()




# MOVING AND AVOIDING OBSTACLE BUT SLOW



# #!/usr/bin/env python3
# import rclpy
# from rclpy.node import Node
# from geometry_msgs.msg import TwistStamped
# from nav_msgs.msg import Odometry
# from geometry_msgs.msg import Pose2D
# from tf_transformations import euler_from_quaternion
# from visualization_msgs.msg import Marker
# from std_msgs.msg import ColorRGBA
# from sensor_msgs.msg import LaserScan
# import math
# import random
# import threading
# from matplotlib import pyplot as plt
# from matplotlib.animation import FuncAnimation

# class EnhancedNavigator(Node):
#     def __init__(self):
#         super().__init__('enhanced_navigator')
        
#         # Publishers and Subscribers
#         self.cmd_vel_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
#         self.marker_pub = self.create_publisher(Marker, '/visualization_marker', 10)
#         self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
#         self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

#         # Control parameters
#         self.linear_speed = 0.15
#         self.angular_speed = 0.3
#         self.min_front_distance = 0.6
#         self.min_side_distance = 0.4
#         self.front_angle_width = 40
#         self.side_angle_width = 20
#         self.collision_threshold = 0.5

#         # Navigation parameters
#         self.goal = Pose2D(x=5.0, y=5.0, theta=0.0)  # Default goal
#         self.current_pose = Pose2D()
#         self.navigation_active = True

#         # PID controllers
#         self.kp_ang = 1.5
#         self.ki_ang = 0.0
#         self.kd_ang = 0.3
#         self.prev_ang_err = 0.0
#         self.int_ang_err = 0.0

#         self.kp_lin = 0.5
#         self.ki_lin = 0.0
#         self.kd_lin = 0.1
#         self.prev_lin_err = 0.0
#         self.int_lin_err = 0.0

#         # State variables
#         self.current_cmd = TwistStamped()
#         self.current_cmd.header.frame_id = 'base_link'
#         self.obstacle_detected = False
#         self.turn_direction = 1
#         self.at_goal = False

#         # Timer for control loop
#         self.timer = self.create_timer(0.1, self.navigation_control)

#         # Visualization and plotting
#         self.start_time = self.get_clock().now().nanoseconds / 1e9
#         self.time_data = []
#         self.distance_data = []
#         self.linear_x_data = []
#         self.angle_error_data = []
#         self.angular_z_data = []

#         # Start plotting thread
#         threading.Thread(target=self.start_plotting, daemon=True).start()

#     def scan_callback(self, msg):
#         # Front sector detection
#         front_angle_rad = math.radians(self.front_angle_width)
#         center_index = len(msg.ranges) // 2
#         front_start = center_index - int(front_angle_rad / msg.angle_increment)
#         front_end = center_index + int(front_angle_rad / msg.angle_increment)
#         front_ranges = msg.ranges[front_start:front_end]

#         # Side sector detection
#         side_angle_rad = math.radians(self.side_angle_width)
#         right_start = int((-math.pi/2 - side_angle_rad - msg.angle_min) / msg.angle_increment)
#         right_end = int((-math.pi/2 + side_angle_rad - msg.angle_min) / msg.angle_increment)
#         right_ranges = msg.ranges[right_start:right_end]

#         left_start = int((math.pi/2 - side_angle_rad - msg.angle_min) / msg.angle_increment)
#         left_end = int((math.pi/2 + side_angle_rad - msg.angle_min) / msg.angle_increment)
#         left_ranges = msg.ranges[left_start:left_end]

#         # Filter valid ranges
#         def get_valid(ranges):
#             return [r for r in ranges if msg.range_min < r < msg.range_max]

#         front_valid = get_valid(front_ranges)
#         right_valid = get_valid(right_ranges)
#         left_valid = get_valid(left_ranges)

#         # Determine closest distances
#         front_min = min(front_valid) if front_valid else float('inf')
#         right_min = min(right_valid) if right_valid else float('inf')
#         left_min = min(left_valid) if left_valid else float('inf')

#         # Obstacle detection logic
#         if front_min < self.min_front_distance:
#             self.obstacle_detected = True
#             self.turn_direction = 1 if right_min < left_min else -1
#         elif right_min < self.min_side_distance:
#             self.obstacle_detected = True
#             self.turn_direction = 1
#         elif left_min < self.min_side_distance:
#             self.obstacle_detected = True
#             self.turn_direction = -1
#         else:
#             self.obstacle_detected = False

#     def publish_goal_marker(self):
#         marker = Marker()
#         marker.header.frame_id = "odom"
#         marker.header.stamp = self.get_clock().now().to_msg()
#         marker.ns = "goal_marker"
#         marker.id = 0
#         marker.type = Marker.SPHERE
#         marker.action = Marker.ADD
#         marker.pose.position.x = self.goal.x
#         marker.pose.position.y = self.goal.y
#         marker.pose.position.z = 0.1
#         marker.pose.orientation.w = 1.0
#         marker.scale.x = 0.2
#         marker.scale.y = 0.2
#         marker.scale.z = 0.2
#         marker.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
#         self.marker_pub.publish(marker)

#     def navigation_control(self):
#         self.publish_goal_marker()

#         # Update timestamp
#         now = self.get_clock().now()
#         self.current_cmd.header.stamp = now.to_msg()

#         # Skip if at goal
#         if self.at_goal:
#             self.current_cmd.twist.linear.x = 0.0
#             self.current_cmd.twist.angular.z = 0.0
#             self.cmd_vel_pub.publish(self.current_cmd)
#             return

#         # Calculate navigation parameters
#         dx = self.goal.x - self.current_pose.x
#         dy = self.goal.y - self.current_pose.y
#         distance = math.hypot(dx, dy)
#         angle_to_goal = math.atan2(dy, dx)
#         angle_error = math.atan2(math.sin(angle_to_goal - self.current_pose.theta),
#                                math.cos(angle_to_goal - self.current_pose.theta))

#         # Record data for plotting
#         current_time = self.get_clock().now().nanoseconds / 1e9 - self.start_time
#         self.time_data.append(current_time)
#         self.distance_data.append(distance)
#         self.angle_error_data.append(angle_error)

#         # Obstacle avoidance takes priority
#         if self.obstacle_detected:
#             self.current_cmd.twist.linear.x = self.linear_speed * 0.3
#             self.current_cmd.twist.angular.z = self.angular_speed * self.turn_direction
#             self.linear_x_data.append(self.current_cmd.twist.linear.x)
#             self.angular_z_data.append(self.current_cmd.twist.angular.z)
#             self.get_logger().info("Avoiding obstacle", throttle_duration_sec=1.0)
#         else:
#             # Normal navigation
#             if abs(angle_error) > 0.1:  # Angular correction
#                 self.int_ang_err += angle_error
#                 derivative = angle_error - self.prev_ang_err
#                 ang_output = (self.kp_ang * angle_error +
#                              self.ki_ang * self.int_ang_err +
#                              self.kd_ang * derivative)
#                 self.current_cmd.twist.angular.z = max(min(ang_output, 1.5), -1.5)
#                 self.current_cmd.twist.linear.x = 0.0
#                 self.prev_ang_err = angle_error
#             elif distance > 0.1:  # Linear movement
#                 self.int_lin_err += distance
#                 derivative = distance - self.prev_lin_err
#                 lin_output = (self.kp_lin * distance +
#                               self.ki_lin * self.int_lin_err +
#                               self.kd_lin * derivative)
#                 self.current_cmd.twist.linear.x = max(min(lin_output, 0.5), 0.0)
#                 self.current_cmd.twist.angular.z = 0.0
#                 self.prev_lin_err = distance
#             else:  # At goal
#                 self.current_cmd.twist.linear.x = 0.0
#                 self.current_cmd.twist.angular.z = 0.0
#                 self.at_goal = True
#                 self.get_logger().info("Goal reached!")

#             self.linear_x_data.append(self.current_cmd.twist.linear.x)
#             self.angular_z_data.append(self.current_cmd.twist.angular.z)

#         self.cmd_vel_pub.publish(self.current_cmd)

#     def odom_callback(self, msg):
#         position = msg.pose.pose.position
#         orientation = msg.pose.pose.orientation
#         self.current_pose.x = position.x
#         self.current_pose.y = position.y
#         q = (orientation.x, orientation.y, orientation.z, orientation.w)
#         _, _, yaw = euler_from_quaternion(q)
#         self.current_pose.theta = yaw

#     def start_plotting(self):
#         plt.ion()
#         fig, axs = plt.subplots(2, 1, figsize=(10, 6))

#         def update_plot(_):
#             if len(self.time_data) < 2:
#                 return
#             axs[0].clear()
#             axs[1].clear()

#             axs[0].plot(self.time_data, self.distance_data, label='Distance')
#             axs[0].plot(self.time_data, self.linear_x_data, label='Linear Velocity')
#             axs[0].set_title("Navigation Metrics")
#             axs[0].legend()
#             axs[0].grid(True)

#             axs[1].plot(self.time_data, self.angle_error_data, label='Angle Error')
#             axs[1].plot(self.time_data, self.angular_z_data, label='Angular Velocity')
#             axs[1].set_title("Control Outputs")
#             axs[1].legend()
#             axs[1].grid(True)
#             axs[1].set_xlabel("Time (s)")

#             plt.tight_layout()

#         FuncAnimation(fig, update_plot, interval=200)
#         plt.show(block=True)

#     def set_goal(self, x, y):
#         self.goal = Pose2D(x=x, y=y, theta=0.0)
#         self.at_goal = False
#         self.get_logger().info(f"New goal set at ({x}, {y})")

# def main(args=None):
#     rclpy.init(args=args)
#     navigator = EnhancedNavigator()
    
#     # Set a random goal (or you can set specific coordinates)
#     navigator.set_goal(random.uniform(-1.5, 7.5), random.uniform(-1.5, 7.5))
    
#     try:
#         rclpy.spin(navigator)
#     except KeyboardInterrupt:
#         # Send stop command before exiting
#         stop_cmd = TwistStamped()
#         stop_cmd.header.frame_id = 'base_link'
#         stop_cmd.header.stamp = navigator.get_clock().now().to_msg()
#         navigator.cmd_vel_pub.publish(stop_cmd)
#         navigator.get_logger().info("Shutting down - sent stop command")
    
#     navigator.destroy_node()
#     rclpy.shutdown()

# if __name__ == '__main__':
#     main()







# #!/usr/bin/env python3
# import rclpy
# from rclpy.node import Node
# from geometry_msgs.msg import TwistStamped
# from nav_msgs.msg import Odometry
# from geometry_msgs.msg import Pose2D
# from tf_transformations import euler_from_quaternion
# from visualization_msgs.msg import Marker
# from std_msgs.msg import ColorRGBA
# from sensor_msgs.msg import LaserScan
# import math
# import random
# import threading
# from matplotlib import pyplot as plt
# from matplotlib.animation import FuncAnimation

# class EnhancedNavigator(Node):
#     def __init__(self):
#         super().__init__('enhanced_navigator')

#         # Publishers and Subscribers
#         self.cmd_vel_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
#         self.marker_pub = self.create_publisher(Marker, '/visualization_marker', 10)
#         self.odom_sub = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
#         self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)

#         # Optimized control parameters for faster movement
#         self.max_linear_speed = 0.5
#         self.max_angular_speed = 1.0
#         self.min_front_distance = 0.8
#         self.min_side_distance = 0.6
#         self.front_angle_width = 90  # Wider detection angle
#         self.side_angle_width = 45   # Wider side detection
#         self.collision_threshold = 0.6

#         # Navigation parameters
#         self.goal = Pose2D(x=5.0, y=5.0, theta=0.0)
#         self.current_pose = Pose2D()
#         self.navigation_active = True

#         # PID controllers
#         self.kp_ang = 2.0
#         self.ki_ang = 0.1
#         self.kd_ang = 0.5
#         self.prev_ang_err = 0.0
#         self.int_ang_err = 0.0

#         self.kp_lin = 0.8
#         self.ki_lin = 0.05
#         self.kd_lin = 0.2
#         self.prev_lin_err = 0.0
#         self.int_lin_err = 0.0

#         # State variables
#         self.current_cmd = TwistStamped()
#         self.current_cmd.header.frame_id = 'base_link'
#         self.obstacle_detected = False
#         self.turn_direction = 1
#         self.at_goal = False
#         self.emergency_stop = False
#         self.front_min = float('inf')
#         self.left_min = float('inf')
#         self.right_min = float('inf')

#         # Timer
#         self.timer = self.create_timer(0.05, self.navigation_control)

#         # Visualization and plotting
#         self.start_time = self.get_clock().now().nanoseconds / 1e9
#         self.time_data = []
#         self.distance_data = []
#         self.linear_x_data = []
#         self.angle_error_data = []
#         self.angular_z_data = []

#         threading.Thread(target=self.start_plotting, daemon=True).start()

#     def scan_callback(self, msg):
#         front_angle_rad = math.radians(self.front_angle_width)
#         center_index = len(msg.ranges) // 2
#         front_start = center_index - int(front_angle_rad / msg.angle_increment)
#         front_end = center_index + int(front_angle_rad / msg.angle_increment)
#         front_ranges = msg.ranges[front_start:front_end]

#         side_angle_rad = math.radians(self.side_angle_width)
#         right_start = int((-math.pi/2 - side_angle_rad - msg.angle_min) / msg.angle_increment)
#         right_end = int((-math.pi/2 + side_angle_rad - msg.angle_min) / msg.angle_increment)
#         right_ranges = msg.ranges[right_start:right_end]

#         left_start = int((math.pi/2 - side_angle_rad - msg.angle_min) / msg.angle_increment)
#         left_end = int((math.pi/2 + side_angle_rad - msg.angle_min) / msg.angle_increment)
#         left_ranges = msg.ranges[left_start:left_end]

#         def get_valid(ranges):
#             return [r for r in ranges if msg.range_min < r < msg.range_max]

#         front_valid = get_valid(front_ranges)
#         right_valid = get_valid(right_ranges)
#         left_valid = get_valid(left_ranges)

#         front_min = min(front_valid) if front_valid else float('inf')
#         right_min = min(right_valid) if right_valid else float('inf')
#         left_min = min(left_valid) if left_valid else float('inf')

#         self.emergency_stop = (front_min < 0.25) or (right_min < 0.25) or (left_min < 0.25)

#         dynamic_front_thresh = self.min_front_distance + (0.2 * abs(self.current_cmd.twist.linear.x))
#         dynamic_side_thresh = self.min_side_distance + (0.1 * abs(self.current_cmd.twist.linear.x))

#         if front_min < dynamic_front_thresh:
#             self.obstacle_detected = True
#             self.turn_direction = 1 if right_min < left_min else -1
#         elif right_min < dynamic_side_thresh:
#             self.obstacle_detected = True
#             self.turn_direction = 1
#         elif left_min < dynamic_side_thresh:
#             self.obstacle_detected = True
#             self.turn_direction = -1
#         else:
#             self.obstacle_detected = False

#         self.front_min = front_min
#         self.left_min = left_min
#         self.right_min = right_min

#     def publish_goal_marker(self):
#         marker = Marker()
#         marker.header.frame_id = "odom"
#         marker.header.stamp = self.get_clock().now().to_msg()
#         marker.ns = "goal_marker"
#         marker.id = 0
#         marker.type = Marker.SPHERE
#         marker.action = Marker.ADD
#         marker.pose.position.x = self.goal.x
#         marker.pose.position.y = self.goal.y
#         marker.pose.position.z = 0.1
#         marker.pose.orientation.w = 1.0
#         marker.scale.x = 0.2
#         marker.scale.y = 0.2
#         marker.scale.z = 0.2
#         marker.color = ColorRGBA(r=1.0, g=0.0, b=0.0, a=1.0)
#         self.marker_pub.publish(marker)

#     def navigation_control(self):
#         self.publish_goal_marker()
#         now = self.get_clock().now()
#         self.current_cmd.header.stamp = now.to_msg()

#         # --- Goal Check ---
#         if self.at_goal:
#             self.current_cmd.twist.linear.x = 0.0
#             self.current_cmd.twist.angular.z = 0.0
#             self.cmd_vel_pub.publish(self.current_cmd)
#             return

#         # --- Emergency Stop ---
#         if self.emergency_stop:
#             self.current_cmd.twist.linear.x = 0.0
#             self.current_cmd.twist.angular.z = 0.0
#             self.cmd_vel_pub.publish(self.current_cmd)
#             self.get_logger().warn("EMERGENCY STOP ACTIVATED!", throttle_duration_sec=0.5)
#             return

#         # --- Navigation Parameters ---
#         dx = self.goal.x - self.current_pose.x
#         dy = self.goal.y - self.current_pose.y
#         distance = math.hypot(dx, dy)
#         angle_to_goal = math.atan2(dy, dx)
#         angle_error = math.atan2(math.sin(angle_to_goal - self.current_pose.theta),
#                                 math.cos(angle_to_goal - self.current_pose.theta))

#         current_time = self.get_clock().now().nanoseconds / 1e9 - self.start_time
#         self.time_data.append(current_time)
#         self.distance_data.append(distance)
#         self.angle_error_data.append(angle_error)

#         # --- Stuck Detection ---
#         if not hasattr(self, "stuck_timer"):
#             self.stuck_timer = now
#             self.last_pose = Pose2D()
#             self.last_pose.x = self.current_pose.x
#             self.last_pose.y = self.current_pose.y
#             self.last_pose.theta = self.current_pose.theta
#         else:
#             dt = (now - self.stuck_timer).nanoseconds / 1e9
#             moved = math.hypot(self.current_pose.x - self.last_pose.x, self.current_pose.y - self.last_pose.y)
#             if dt > 3.0 and moved < 0.05:
#                 self.get_logger().warn("STUCK DETECTED! Executing escape.")
#                 self.current_cmd.twist.linear.x = -0.2  # reverse
#                 self.current_cmd.twist.angular.z = self.max_angular_speed * random.choice([-1, 1])
#                 self.cmd_vel_pub.publish(self.current_cmd)
#                 self.stuck_timer = now
#                 self.last_pose = Pose2D()
#                 self.last_pose.x = self.current_pose.x
#                 self.last_pose.y = self.current_pose.y
#                 self.last_pose.theta = self.current_pose.theta
#                 return
#             elif dt > 3.0:
#                 self.stuck_timer = now
#                 self.last_pose = Pose2D()
#                 self.last_pose.x = self.current_pose.x
#                 self.last_pose.y = self.current_pose.y
#                 self.last_pose.theta = self.current_pose.theta

#         # --- Obstacle Avoidance ---
#         if self.obstacle_detected:
#             if not hasattr(self, "avoiding_since") or (now.nanoseconds - self.avoiding_since) > 1e9:
#                 self.avoiding_since = now.nanoseconds

#             self.current_cmd.twist.linear.x = 0.0
#             self.current_cmd.twist.angular.z = self.max_angular_speed * self.turn_direction
#             self.linear_x_data.append(0.0)
#             self.angular_z_data.append(self.current_cmd.twist.angular.z)
#             self.get_logger().info("Avoiding obstacle", throttle_duration_sec=1.0)
#             self.cmd_vel_pub.publish(self.current_cmd)
#             return
#         else:
#             self.avoiding_since = 0

#         # --- Normal Navigation ---
#         if abs(angle_error) > 0.1:
#             self.int_ang_err += angle_error
#             derivative = angle_error - self.prev_ang_err
#             ang_output = (self.kp_ang * angle_error +
#                         self.ki_ang * self.int_ang_err +
#                         self.kd_ang * derivative)
#             self.current_cmd.twist.angular.z = max(min(ang_output, self.max_angular_speed), -self.max_angular_speed)
#             self.current_cmd.twist.linear.x = 0.1
#             self.prev_ang_err = angle_error
#         elif distance > 0.1:
#             self.int_lin_err += distance
#             derivative = distance - self.prev_lin_err
#             lin_output = (self.kp_lin * distance +
#                         self.ki_lin * self.int_lin_err +
#                         self.kd_lin * derivative)
#             speed_scale = min(1.0, distance / 2.0)
#             self.current_cmd.twist.linear.x = max(min(lin_output, self.max_linear_speed * speed_scale), 0.0)
#             self.current_cmd.twist.angular.z = 0.0
#             self.prev_lin_err = distance
#         else:
#             self.current_cmd.twist.linear.x = 0.0
#             self.current_cmd.twist.angular.z = 0.0
#             self.at_goal = True
#             self.get_logger().info("Goal reached!")

#         self.linear_x_data.append(self.current_cmd.twist.linear.x)
#         self.angular_z_data.append(self.current_cmd.twist.angular.z)
#         self.cmd_vel_pub.publish(self.current_cmd)

#     def odom_callback(self, msg):
#         position = msg.pose.pose.position
#         orientation = msg.pose.pose.orientation
#         self.current_pose.x = position.x
#         self.current_pose.y = position.y
#         q = (orientation.x, orientation.y, orientation.z, orientation.w)
#         _, _, yaw = euler_from_quaternion(q)
#         self.current_pose.theta = yaw

#     def start_plotting(self):
#         plt.ion()
#         fig, axs = plt.subplots(2, 1, figsize=(10, 6))

#         def update_plot(_):
#             if len(self.time_data) < 2:
#                 return
#             axs[0].clear()
#             axs[1].clear()

#             axs[0].plot(self.time_data, self.distance_data, label='Distance')
#             axs[0].plot(self.time_data, self.linear_x_data, label='Linear Velocity')
#             axs[0].set_title("Navigation Metrics")
#             axs[0].legend()
#             axs[0].grid(True)

#             axs[1].plot(self.time_data, self.angle_error_data, label='Angle Error')
#             axs[1].plot(self.time_data, self.angular_z_data, label='Angular Velocity')
#             axs[1].set_title("Control Outputs")
#             axs[1].legend()
#             axs[1].grid(True)
#             axs[1].set_xlabel("Time (s)")

#             plt.tight_layout()

#         FuncAnimation(fig, update_plot, interval=200)
#         plt.show(block=True)

#     def set_goal(self, x, y):
#         self.goal = Pose2D(x=x, y=y, theta=0.0)
#         self.at_goal = False
#         self.get_logger().info(f"New goal set at ({x}, {y})")


# def main(args=None):
#     rclpy.init(args=args)
#     navigator = EnhancedNavigator()
#     navigator.set_goal(random.uniform(-1.5, 7.5), random.uniform(-1.5, 7.5))

#     try:
#         rclpy.spin(navigator)
#     except KeyboardInterrupt:
#         stop_cmd = TwistStamped()
#         stop_cmd.header.frame_id = 'base_link'
#         stop_cmd.header.stamp = navigator.get_clock().now().to_msg()
#         navigator.cmd_vel_pub.publish(stop_cmd)
#         navigator.get_logger().info("Shutting down - sent stop command")

#     navigator.destroy_node()
#     rclpy.shutdown()

# if __name__ == '__main__':
#     main()

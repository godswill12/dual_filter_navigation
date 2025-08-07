# #!/usr/bin/env python3
# import rclpy
# from rclpy.node import Node
# from nav_msgs.msg import Odometry
# import matplotlib.pyplot as plt
# import numpy as np

# class TopicPlotter(Node):
#     def __init__(self):
#         super().__init__('topic_plotter')
#         self.odom_x = []
#         self.filtered_x = []
#         self.time = []
#         self.start_time = self.get_clock().now().nanoseconds * 1e-9

#         # Subscribers
#         self.odom_sub = self.create_subscription(
#             Odometry, '/odom', self.odom_callback, 10)
#         self.filtered_sub = self.create_subscription(
#             Odometry, '/odometry/filtered', self.filtered_callback, 10)

#         # Set up matplotlib
#         plt.ion()  # Interactive mode
#         self.fig, self.ax = plt.subplots()
#         self.ax.set_xlabel('Time (s)')
#         self.ax.set_ylabel('X Position')
#         self.ax.set_title('Odometry vs Filtered Odometry')
#         self.odom_line, = self.ax.plot([], [], 'r-', label='Raw Odometry')
#         self.filtered_line, = self.ax.plot([], [], 'b-', label='Filtered Odometry')
#         self.ax.legend()

#     def odom_callback(self, msg):
#         current_time = self.get_clock().now().nanoseconds * 1e-9 - self.start_time
#         self.time.append(current_time)
#         self.odom_x.append(msg.pose.pose.position.x)
#         self.update_plot()

#     def filtered_callback(self, msg):
#         self.filtered_x.append(msg.pose.pose.position.x)
#         self.update_plot()

#     def update_plot(self):
#         if len(self.time) == len(self.odom_x) == len(self.filtered_x):
#             self.odom_line.set_data(self.time, self.odom_x)
#             self.filtered_line.set_data(self.time, self.filtered_x)
#             self.ax.relim()
#             self.ax.autoscale_view()
#             plt.draw()
#             plt.pause(0.01)

# def main(args=None):
#     rclpy.init(args=args)
#     node = TopicPlotter()
#     try:
#         rclpy.spin(node)
#     except KeyboardInterrupt:
#         plt.close()
#     node.destroy_node()
#     rclpy.shutdown()

# if __name__ == '__main__':
#     main()

#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
import matplotlib.pyplot as plt
import numpy as np
from collections import deque  # For efficient rolling window

class TopicPlotter(Node):
    def __init__(self):
        super().__init__('topic_plotter')
        # Use deque with maxlen for automatic rolling window
        self.max_points = 1000  # Adjust based on your needs
        self.odom_x = deque(maxlen=self.max_points)
        self.filtered_x = deque(maxlen=self.max_points)
        self.time = deque(maxlen=self.max_points)
        self.start_time = self.get_clock().now().nanoseconds * 1e-9

        # Subscribers
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10)
        self.filtered_sub = self.create_subscription(
            Odometry, '/odometry/filtered', self.filtered_callback, 10)

        # Set up matplotlib
        plt.ion()  # Interactive mode
        self.fig, self.ax = plt.subplots(figsize=(10, 6))
        self.ax.set_xlabel('Time (s)')
        self.ax.set_ylabel('X Position')
        self.ax.set_title('Odometry vs Filtered Odometry')
        self.odom_line, = self.ax.plot([], [], 'r-', label='Raw Odometry')
        self.filtered_line, = self.ax.plot([], [], 'b-', label='Filtered Odometry')
        self.ax.legend()
        self.ax.grid(True)
        
        # Track last update time to prevent GUI freeze
        self.last_update_time = 0
        self.update_interval = 0.05  # Update plot every 50ms

    def odom_callback(self, msg):
        current_time = self.get_clock().now().nanoseconds * 1e-9 - self.start_time
        self.time.append(current_time)
        self.odom_x.append(msg.pose.pose.position.x)
        self.conditional_update(current_time)

    def filtered_callback(self, msg):
        self.filtered_x.append(msg.pose.pose.position.x)
        # Time check happens in odom_callback to avoid duplicate updates

    def conditional_update(self, current_time):
        """Only update plot at specified intervals"""
        if current_time - self.last_update_time >= self.update_interval:
            self.update_plot()
            self.last_update_time = current_time

    def update_plot(self):
        """Update plot data and redraw"""
        try:
            # Convert deques to lists for plotting
            time_data = list(self.time)
            odom_data = list(self.odom_x)
            filtered_data = list(self.filtered_x)
            
            # Ensure we have matching data lengths
            min_length = min(len(time_data), len(odom_data), len(filtered_data))
            if min_length == 0:
                return

            # Update plot data
            self.odom_line.set_data(time_data[:min_length], odom_data[:min_length])
            self.filtered_line.set_data(time_data[:min_length], filtered_data[:min_length])
            
            # Adjust axes
            self.ax.relim()
            self.ax.autoscale_view(scalex=True, scaley=True)
            
            # Non-blocking draw
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            
        except Exception as e:
            self.get_logger().error(f"Plot update error: {str(e)}")

def main(args=None):
    rclpy.init(args=args)
    node = TopicPlotter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        plt.close('all')  # Ensure all figures are closed
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
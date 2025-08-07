FROM osrf/ros:jazzy-desktop-full

# Install core dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-numpy \
    ros-jazzy-turtlebot3* \
    ros-jazzy-gazebo-ros* \
    ros-jazzy-gazebo-msgs \
    ros-jazzy-nav2* \
    ros-jazzy-navigation2 \
    ros-jazzy-nav2-bringup \
    ros-jazzy-robot-state-publisher \
    ros-jazzy-joint-state-publisher \
    ros-jazzy-xacro \
    ros-jazzy-urdf-tutorial \
    ros-jazzy-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

# Create workspace
WORKDIR /ros_ws

# Basic environment setup
RUN echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc && \
    echo "export TURTLEBOT3_MODEL=waffle" >> ~/.bashrc && \
    echo "export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp" >> ~/.bashrc && \
    echo "export GAZEBO_MODEL_PATH=/opt/ros/jazzy/share/turtlebot3_gazebo/models" >> ~/.bashrc

CMD ["bash"]

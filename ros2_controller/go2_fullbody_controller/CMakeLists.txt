cmake_minimum_required(VERSION 3.5)
project(go2_fullbody_controller)

find_package(ament_cmake REQUIRED)
find_package(rclpy REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)

install(DIRECTORY
  launch
  policy
  DESTINATION share/${PROJECT_NAME})

# Install Python executables
install(PROGRAMS
  scripts/go2_fullbody_controller_pos.py
  DESTINATION lib/${PROJECT_NAME})

ament_package()

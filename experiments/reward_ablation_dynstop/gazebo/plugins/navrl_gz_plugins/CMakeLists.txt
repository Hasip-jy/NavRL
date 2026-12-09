cmake_minimum_required(VERSION 3.5)
project(navrl_gz_plugins)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(gazebo_dev REQUIRED)
find_package(gazebo_ros REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

add_library(navrl_quadrotor SHARED src/quadrotor_plugin.cc)
target_include_directories(navrl_quadrotor PUBLIC ${EIGEN3_INCLUDE_DIR})
ament_target_dependencies(navrl_quadrotor gazebo_dev gazebo_ros rclcpp geometry_msgs)

add_library(navrl_dyn_obstacle SHARED src/dyn_obstacle_plugin.cc)
ament_target_dependencies(navrl_dyn_obstacle gazebo_dev gazebo_ros rclcpp std_msgs)

install(TARGETS navrl_quadrotor navrl_dyn_obstacle LIBRARY DESTINATION lib)
ament_package()

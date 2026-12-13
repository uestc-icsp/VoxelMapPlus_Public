# Message-only stand-in for livox_ros_driver (VoxelMap++ only needs CustomMsg.h;
# the real driver additionally requires the Livox-SDK library and hardware).
cmake_minimum_required(VERSION 3.0.2)
project(livox_ros_driver)
find_package(catkin REQUIRED COMPONENTS std_msgs message_generation)
add_message_files(FILES CustomPoint.msg CustomMsg.msg)
generate_messages(DEPENDENCIES std_msgs)
catkin_package(CATKIN_DEPENDS std_msgs message_runtime)

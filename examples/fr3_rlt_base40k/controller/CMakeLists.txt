cmake_minimum_required(VERSION 3.16)

project(fr3_realtime_libfranka LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)

# Ruckig is used as a local C++ library only; no ROS node or cloud client.
find_package(ruckig CONFIG REQUIRED HINTS
  /opt/ros/jazzy/lib/x86_64-linux-gnu/cmake/ruckig
  /opt/ros/jazzy/lib/aarch64-linux-gnu/cmake/ruckig)

find_package(Franka QUIET)
if(NOT Franka_FOUND)
  set(FR3_LIBFRANKA_SOURCE
      "${CMAKE_CURRENT_SOURCE_DIR}/libfranka-0.21.1"
      CACHE PATH "Path to a libfranka source checkout")
  if(EXISTS "${FR3_LIBFRANKA_SOURCE}/CMakeLists.txt")
    message(STATUS "FrankaConfig.cmake not found; building bundled libfranka from ${FR3_LIBFRANKA_SOURCE}")
    set(BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GENERATE_PYLIBFRANKA OFF CACHE BOOL "" FORCE)
    if(DEFINED ENV{CONDA_PREFIX} AND NOT DEFINED EIGEN3_INCLUDE_DIRS)
      set(EIGEN3_INCLUDE_DIRS "$ENV{CONDA_PREFIX}/include/eigen3" CACHE PATH "" FORCE)
    endif()
    add_subdirectory("${FR3_LIBFRANKA_SOURCE}" "${CMAKE_BINARY_DIR}/libfranka" EXCLUDE_FROM_ALL)
  else()
    message(FATAL_ERROR
      "Could not find FrankaConfig.cmake and no libfranka source checkout was found at:\n"
      "  ${FR3_LIBFRANKA_SOURCE}\n"
      "Either install libfranka into $CONDA_PREFIX, or clone it here with:\n"
      "  git clone --branch 0.21.1 --depth 1 --recurse-submodules "
      "https://github.com/frankarobotics/libfranka.git libfranka-0.21.1")
  endif()
endif()
find_package(cppzmq REQUIRED)
find_package(Eigen3 REQUIRED)
find_path(MSGPACK_INCLUDE_DIR msgpack.hpp REQUIRED)

add_library(fr3_protocol INTERFACE)
target_include_directories(fr3_protocol INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${MSGPACK_INCLUDE_DIR}
)

add_executable(robot_server src/robot_server.cpp)
target_link_libraries(robot_server PRIVATE fr3_protocol Franka::Franka cppzmq Threads::Threads ruckig::ruckig)

add_executable(cartesian_robot_server src/cartesian_robot_server.cpp)
target_link_libraries(cartesian_robot_server PRIVATE fr3_protocol Franka::Franka cppzmq Threads::Threads ruckig::ruckig Eigen3::Eigen)

# Isolated RLT ownership/teleop service; successful baseline target is unchanged.
add_executable(cartesian_rlt_robot_server src/cartesian_rlt_robot_server.cpp)
target_link_libraries(cartesian_rlt_robot_server PRIVATE fr3_protocol Franka::Franka cppzmq Threads::Threads ruckig::ruckig Eigen3::Eigen)

add_executable(readonly_state_publisher src/readonly_state_publisher.cpp)
target_link_libraries(readonly_state_publisher PRIVATE fr3_protocol Franka::Franka cppzmq Threads::Threads)

add_executable(go_home src/go_home.cpp)
target_link_libraries(go_home PRIVATE fr3_protocol Franka::Franka Threads::Threads)

add_executable(lift_5cm src/lift_5cm.cpp)
target_include_directories(lift_5cm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(lift_5cm PRIVATE Franka::Franka Threads::Threads)

add_executable(replay_trajectory src/replay_trajectory.cpp)
target_include_directories(replay_trajectory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(replay_trajectory PRIVATE Franka::Franka Threads::Threads)

include(CTest)
if(BUILD_TESTING)
  add_executable(rlt_reset_test tests/rlt_reset_test.cpp)
  target_link_libraries(rlt_reset_test PRIVATE fr3_protocol ruckig::ruckig Eigen3::Eigen)
  add_test(NAME rlt_reset COMMAND rlt_reset_test)
  add_executable(rlt_reference_test tests/cartesian_rlt_reference_test.cpp)
  target_link_libraries(rlt_reference_test PRIVATE fr3_protocol ruckig::ruckig Eigen3::Eigen)
  add_test(NAME rlt_reference COMMAND rlt_reference_test)
  add_executable(rlt_control_test tests/rlt_control_test.cpp)
  target_link_libraries(rlt_control_test PRIVATE fr3_protocol ruckig::ruckig Eigen3::Eigen)
  add_test(NAME rlt_control COMMAND rlt_control_test)
  add_executable(rlt_server_packet_test tests/rlt_server_packet_test.cpp)
  target_link_libraries(rlt_server_packet_test PRIVATE fr3_protocol Franka::Franka cppzmq Threads::Threads ruckig::ruckig Eigen3::Eigen)
  add_test(NAME rlt_server_packet COMMAND rlt_server_packet_test)
  add_executable(rlt_takeover_replay_test tests/rlt_takeover_replay_test.cpp)
  target_link_libraries(rlt_takeover_replay_test PRIVATE fr3_protocol ruckig::ruckig Eigen3::Eigen)
  add_test(NAME rlt_takeover_replay COMMAND rlt_takeover_replay_test)
  find_program(FR3_TEST_PYTHON NAMES python3 REQUIRED)
  add_executable(cartesian_reference_test tests/cartesian_reference_test.cpp)
  target_link_libraries(cartesian_reference_test PRIVATE fr3_protocol ruckig::ruckig Eigen3::Eigen)
  add_test(NAME cartesian_reference COMMAND cartesian_reference_test)
  add_test(NAME cartesian_server_cli COMMAND ${FR3_TEST_PYTHON}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/cartesian_server_cli_test.py $<TARGET_FILE:cartesian_robot_server>)
  add_executable(relative_lift_trajectory_test tests/relative_lift_trajectory_test.cpp)
  target_include_directories(relative_lift_trajectory_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME relative_lift_trajectory COMMAND relative_lift_trajectory_test)
  add_test(NAME lift_5cm_cli COMMAND ${FR3_TEST_PYTHON}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/lift_5cm_cli_test.py $<TARGET_FILE:lift_5cm>)
  add_executable(lift_pose_command_test tests/lift_pose_command_test.cpp)
  target_include_directories(lift_pose_command_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(lift_pose_command_test PRIVATE Franka::Franka)
  add_test(NAME lift_pose_command COMMAND lift_pose_command_test)
  add_test(NAME position_derivative_config COMMAND ${FR3_TEST_PYTHON}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/position_derivative_config_test.py $<TARGET_FILE:robot_server>)
  add_executable(gripper_command_queue_test tests/gripper_command_queue_test.cpp)
  target_include_directories(gripper_command_queue_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(gripper_command_queue_test PRIVATE Threads::Threads)
  add_test(NAME gripper_command_queue COMMAND gripper_command_queue_test)
  set_tests_properties(gripper_command_queue PROPERTIES TIMEOUT 10)

  add_executable(action_feedback_test tests/action_feedback_test.cpp)
  target_link_libraries(action_feedback_test PRIVATE fr3_protocol)
  add_test(NAME action_feedback COMMAND action_feedback_test)

  add_executable(gripper_feedback_test tests/gripper_feedback_test.cpp)
  target_link_libraries(gripper_feedback_test PRIVATE fr3_protocol ruckig::ruckig Threads::Threads)
  add_test(NAME gripper_feedback COMMAND gripper_feedback_test)

  add_executable(joint_velocity_trajectory_test tests/joint_velocity_trajectory_test.cpp)
  target_link_libraries(joint_velocity_trajectory_test PRIVATE fr3_protocol)
  add_test(NAME joint_velocity_trajectory COMMAND joint_velocity_trajectory_test)

  add_executable(joint_position_trajectory_test tests/joint_position_trajectory_test.cpp)
  target_link_libraries(joint_position_trajectory_test PRIVATE fr3_protocol)
  add_test(NAME joint_position_trajectory COMMAND joint_position_trajectory_test)

  add_executable(position_curve_test tests/position_curve_test.cpp)
  target_include_directories(position_curve_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME position_curve COMMAND position_curve_test)

  add_executable(joint_position_limiter_test tests/joint_position_limiter_test.cpp)
  target_include_directories(joint_position_limiter_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(joint_position_limiter_test PRIVATE Franka::Franka)
  add_test(NAME joint_position_limiter COMMAND joint_position_limiter_test)

  add_executable(joint_position_reference_test tests/joint_position_reference_test.cpp)
  target_include_directories(joint_position_reference_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(joint_position_reference_test PRIVATE ruckig::ruckig)
  add_test(NAME joint_position_reference COMMAND joint_position_reference_test)

  add_executable(independent_braking_test tests/independent_braking_test.cpp)
  target_include_directories(independent_braking_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(independent_braking_test PRIVATE ruckig::ruckig)
  add_test(NAME independent_braking COMMAND independent_braking_test)

  add_executable(position_reference_feedback_test tests/position_reference_feedback_test.cpp)
  target_link_libraries(position_reference_feedback_test PRIVATE fr3_protocol)
  add_test(NAME position_reference_feedback COMMAND position_reference_feedback_test)

  add_executable(position_chain_replay tests/position_chain_replay.cpp)
  target_link_libraries(position_chain_replay PRIVATE fr3_protocol Franka::Franka ruckig::ruckig)

  add_executable(replay_trajectory_test tests/replay_trajectory_test.cpp)
  target_include_directories(replay_trajectory_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME replay_trajectory COMMAND replay_trajectory_test)

  add_executable(gripper_reset_test tests/gripper_reset_test.cpp)
  target_include_directories(gripper_reset_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(gripper_reset_test PRIVATE Threads::Threads)
  add_test(NAME gripper_reset COMMAND gripper_reset_test)
  set_tests_properties(gripper_reset PROPERTIES TIMEOUT 10)
endif()

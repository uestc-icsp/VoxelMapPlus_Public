# VoxelMap++ (RAL 2024) - ROS 1 Noetic image with a headless LiDAR-inertial demo on NCLT (CPU only).
#
# Build:   docker build --progress=plain -t osrr/uestc-icsp__voxelmapplus_public:demo .
#
# Run the demo: downloads from the public NCLT S3 bucket the 2012-02-02 ground truth (121 MB), the MS25 IMU
# log and the first 250 MB of the Velodyne HDL-32E stream (~254 s), caches them in /data and converts them to
# a ROS 1 bag (1.75 GB); runs voxel_mapping_plus_odom on it, records /aft_mapped_to_init and prints the ATE
# against ground truth and "[demo] RESULT: PASS|FAIL":
#          mkdir -p cache results
#          docker run --rm --name osrr_voxelmapplus -e ROS_DOMAIN_ID=49 --user "$(id -u):$(id -g)" \
#              -v "$PWD/cache":/data -v "$PWD/results":/results osrr/uestc-icsp__voxelmapplus_public:demo
#   env: RATE (rosbag play rate, default 1.0), ROS_PORT (ROS master port, default 11549),
#        ATE_MAX (pass threshold, default 2.0 m: a divergence check, ~0.8 % of the 249 m path),
#        CONFIG (node config, default /demo/velodyne_nclt_demo.yaml)
#
# Interactive / own data:  docker run --rm -it osrr/uestc-icsp__voxelmapplus_public:demo bash
#          roslaunch voxel_map_plus mapping_velodyne.launch rviz:=false   (+ rosbag play <your bag>)
#
# Optional Livox path (CustomMsg + IMU bag, e.g. a Livox Avia bag; prints the end-to-end distance):
#          docker run --rm -e ROS_DOMAIN_ID=49 --user "$(id -u):$(id -g)" -v <bag dir>:/bags:ro -v "$PWD/results":/results \
#              osrr/uestc-icsp__voxelmapplus_public:demo /demo/run_avia.sh /bags/<bag>
#
# The public release needs an IMU: with imu/imu_en false the node prints "only_propag ... disabled" and exits,
# so LiDAR-only data such as KITTI odometry cannot be used.
# livox_ros_driver is replaced by a message-only stub (docker/livox_ros_driver_stub): the real driver needs
# the Livox SDK, and VoxelMap++ only uses its CustomMsg header (the default demo uses the Velodyne path;
# docker/demo/run_avia.sh runs the Livox path on a user-supplied Avia bag).
FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl ca-certificates python3-numpy \
        libeigen3-dev libpcl-dev libceres-dev libopencv-dev libssl-dev \
        ros-noetic-pcl-ros ros-noetic-pcl-conversions ros-noetic-cv-bridge ros-noetic-tf \
        ros-noetic-eigen-conversions ros-noetic-nav-msgs ros-noetic-message-generation \
        ros-noetic-rosbag ros-noetic-image-transport \
    && rm -rf /var/lib/apt/lists/*

COPY docker/livox_ros_driver_stub /catkin_ws/src/livox_ros_driver
COPY . /catkin_ws/src/VoxelMapPlus
# upstream CMakeLists passes -DMP_PROC_NUM= "N" (a separate string) on 4-5 core machines: unquote it
RUN sed -i 's/-DMP_PROC_NUM= "${PROC_NUM}"/-DMP_PROC_NUM=${PROC_NUM}/' /catkin_ws/src/VoxelMapPlus/CMakeLists.txt
RUN rm -rf /catkin_ws/src/VoxelMapPlus/docker && cd /catkin_ws && \
    . /opt/ros/noetic/setup.sh && \
    catkin_make -DCMAKE_BUILD_TYPE=Release -j3 livox_ros_driver_generate_messages_cpp voxel_map_plus_generate_messages_cpp && \
    catkin_make -DCMAKE_BUILD_TYPE=Release -j3 && \
    ls -la devel/lib/voxel_map_plus/voxel_mapping_plus_odom
COPY docker/demo /demo

RUN useradd -m -u 1000 demo && mkdir -p /data /results && chown demo:demo /data /results && \
    echo "source /catkin_ws/devel/setup.bash" >> /home/demo/.bashrc
WORKDIR /catkin_ws
USER demo
CMD ["/demo/run_demo.sh"]

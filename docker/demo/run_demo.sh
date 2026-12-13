#!/bin/bash
# VoxelMap++ headless LiDAR-inertial demo on NCLT 2012-02-02 (first ~254 s), CPU only.
#  1. fetches from the public NCLT S3 bucket into ${DATA}/nclt (cached): the ground truth CSV (121 MB),
#     ms25.csv (IMU) from the sensor tarball, and the first 250 MB of the Velodyne tarball (the hits file
#     is time ordered, so a prefix is a shorter recording); converts them to a ROS 1 bag (nclt_to_bag.py);
#  2. runs voxel_mapping_plus_odom on the bag (ROS 1 master on port ${ROS_PORT}) and records
#     /aft_mapped_to_init as a TUM trajectory in ${RESULTS};
#  3. computes the ATE against the NCLT ground truth (eval_nclt.py).
# Prints "[demo] RESULT: PASS" if poses were produced for >= 90 % of the scans and ATE < ${ATE_MAX} m.
set -u
DATA=${DATA:-/data}; RESULTS=${RESULTS:-/results}; RATE=${RATE:-1.0}; ATE_MAX=${ATE_MAX:-2.0}
ROS_PORT=${ROS_PORT:-11549}; CONFIG=${CONFIG:-/demo/velodyne_nclt_demo.yaml}; VEL_MB=${VEL_MB:-250}
export ROS_MASTER_URI=http://localhost:${ROS_PORT} ROS_HOME=${RESULTS}/ros_home
N=$DATA/nclt; RAW=$N/raw; BAG=$N/nclt_2012-02-02_head.bag; GT=$N/groundtruth_2012-02-02.csv
mkdir -p "$RAW" "$RESULTS" "$ROS_HOME" || exit 1
# shellcheck disable=SC1091
source /catkin_ws/devel/setup.bash
B=https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu
s=2012-02-02

# --- 1. data ----------------------------------------------------------------------------
[ -s "$GT" ] || curl -sSfL "$B/ground_truth/groundtruth_$s.csv" -o "$GT" || exit 1
if [ ! -s "$BAG" ]; then
  echo "[demo] downloading NCLT $s (IMU + first ${VEL_MB} MB of Velodyne data) ..."
  [ -s "$RAW/ms25.csv" ] || curl -sSfL "$B/sensor_data/${s}_sen.tar.gz" | \
      tar xzf - -C "$RAW" --strip-components=1 --wildcards '*/ms25.csv'
  # a byte-range prefix of the gzip stream: tar reports the truncation, which is expected
  [ -s "$RAW/velodyne_hits.bin" ] || curl -sSL -r 0-$((VEL_MB * 1000000)) "$B/velodyne_data/${s}_vel.tar.gz" | \
      tar xzf - -C "$RAW" --strip-components=1 2>/dev/null
  python3 /demo/nclt_to_bag.py "$RAW" "$BAG" 1e9 2.0 || exit 1   # 2 m blind: drop the robot body
fi

# --- 2. run VoxelMap++ ----------------------------------------------------------------------
NSCAN=$(rosbag info -y -k topics "$BAG" | awk '/velodyne_points/{f=1} f && /messages:/{print $2; exit}')
echo "[demo] === Running VoxelMap++ on NCLT $s head ($NSCAN scans, rosbag rate ${RATE}, config ${CONFIG}) ==="
OUT=$RESULTS/voxelmapplus_nclt_tum.txt; rm -f "$OUT"
roscore -p "$ROS_PORT" > "$RESULTS/roscore.log" 2>&1 &
for _ in $(seq 30); do rostopic list >/dev/null 2>&1 && break; sleep 1; done
# the node stamps /aft_mapped_to_init with ros::Time::now(): play the bag with --clock so stamps are bag time
rosparam set /use_sim_time true
python3 /demo/odom_to_tum.py /aft_mapped_to_init "$OUT" > "$RESULTS/recorder.log" 2>&1 &
roslaunch /demo/mapping_nclt_demo.launch config:="$CONFIG" > "$RESULTS/voxelmapplus.log" 2>&1 &
sleep 4
START=$(date +%s)
rosbag play -q --clock -r "$RATE" "$BAG" > "$RESULTS/rosbag.log" 2>&1
# give the node time to drain its queue: stop once the trajectory file stops growing
PREV=-1
for _ in $(seq 120); do
  CUR=$( [ -s "$OUT" ] && wc -l < "$OUT" || echo 0 )
  [ "$CUR" -eq "$PREV" ] && break; PREV=$CUR; sleep 2
done
END=$(date +%s)
rosnode kill -a >/dev/null 2>&1; sleep 2; kill %3 %2 %1 2>/dev/null; wait 2>/dev/null
NPOSE=$( [ -s "$OUT" ] && wc -l < "$OUT" || echo 0 )
echo "[demo] wall time $((END-START)) s, poses written: $NPOSE / $NSCAN scans"
grep -E "\[ Time \]" "$RESULTS/voxelmapplus.log" | tail -7 | sed 's/^/[demo] last scan: /'
[ "$NPOSE" -gt 10 ] || { grep -v '^ \* ' "$RESULTS/voxelmapplus.log" | tail -30; echo "[demo] RESULT: FAIL (no trajectory)"; exit 1; }

# --- 3. evaluate ----------------------------------------------------------------------------
python3 /demo/eval_nclt.py "$OUT" "$GT" voxelmapplus_nclt | tee "$RESULTS/eval_nclt.txt"
ATE=$(sed -n 's/^ATE=\([0-9.]*\).*/\1/p' "$RESULTS/eval_nclt.txt")
echo "[demo] reference: FAST-LIO2 on the same NCLT segment 0.42 m ATE (OSRR replication of hku-mars/FAST_LIO); the VoxelMap++ paper evaluates on M2DGR (not run here)"
if python3 -c "import sys; n, s, a, m = map(float, sys.argv[1:]); sys.exit(0 if n >= 0.9 * s and a < m else 1)" \
     "$NPOSE" "$NSCAN" "${ATE:-nan}" "$ATE_MAX"; then
  echo "[demo] RESULT: PASS (NCLT $s head: $NPOSE/$NSCAN poses, ATE ${ATE} m < ${ATE_MAX} m)"
else
  echo "[demo] RESULT: FAIL (NCLT $s head: $NPOSE/$NSCAN poses, ATE ${ATE:-nan} m)"; exit 1
fi

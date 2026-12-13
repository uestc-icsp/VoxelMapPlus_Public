#!/bin/bash
# Optional second demo: VoxelMap++ on the native Livox path (lidar_type 1, livox_ros_driver/CustomMsg).
#   run_avia.sh <bag with /livox/lidar (CustomMsg) and /livox/imu>
# Tested with the LI-Init Avia bag avia_500ms_indoor.bag (212 MB, Google Drive file 1ZeuSIpWd86Q8NVRIMAVxI6zdKaWPDgUS)
# after undoing its injected IMU delay (IMU stamps +0.5 s, see the replication log). The bag has no ground truth
# and starts and ends at about the same place, so the end-to-end distance is reported (the paper's metric for
# its own Livox data). Prints "[avia] RESULT: PASS" if poses were produced for >= 90 % of the scans and the
# end-to-end distance is below ${E2E_MAX} m.
set -u
BAG=${1:?bag}; RESULTS=${RESULTS:-/results}; RATE=${RATE:-1.0}; E2E_MAX=${E2E_MAX:-1.0}
ROS_PORT=${ROS_PORT:-11549}; CONFIG=${CONFIG:-/demo/livox_avia_demo.yaml}
export ROS_MASTER_URI=http://localhost:${ROS_PORT} ROS_HOME=${RESULTS}/ros_home
mkdir -p "$RESULTS" "$ROS_HOME" || exit 1
# shellcheck disable=SC1091
source /catkin_ws/devel/setup.bash
NSCAN=$(rosbag info -y -k topics "$BAG" | awk '/livox\/lidar/{f=1} f && /messages:/{print $2; exit}')
echo "[avia] === Running VoxelMap++ on $(basename "$BAG") ($NSCAN scans, rate ${RATE}) ==="
OUT=$RESULTS/voxelmapplus_avia_tum.txt; rm -f "$OUT"
roscore -p "$ROS_PORT" > "$RESULTS/roscore_avia.log" 2>&1 &
for _ in $(seq 30); do rostopic list >/dev/null 2>&1 && break; sleep 1; done
rosparam set /use_sim_time true
python3 /demo/odom_to_tum.py /aft_mapped_to_init "$OUT" > "$RESULTS/recorder_avia.log" 2>&1 &
roslaunch /demo/mapping_nclt_demo.launch config:="$CONFIG" > "$RESULTS/voxelmapplus_avia.log" 2>&1 &
sleep 4
rosbag play -q --clock -r "$RATE" "$BAG" > "$RESULTS/rosbag_avia.log" 2>&1
sleep 3
rosnode kill -a >/dev/null 2>&1; sleep 2; kill %3 %2 %1 2>/dev/null; wait 2>/dev/null
grep "average total" "$RESULTS/voxelmapplus_avia.log" | tail -1 | sed 's/^/[avia] last scan: /'
python3 - "$OUT" "$NSCAN" "$E2E_MAX" <<'PY'
import sys
import numpy as np
t = np.loadtxt(sys.argv[1], ndmin=2)
n, nscan, lim = len(t), int(sys.argv[2]), float(sys.argv[3])
if n < 2:
    print('[avia] RESULT: FAIL (no trajectory)')
    sys.exit(1)
p = t[:, 1:4]
length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
e2e = np.linalg.norm(p[-1] - p[0])
print('[avia] %d poses / %d scans, path length %.2f m, end-to-end %.3f m, max distance from start %.2f m'
      % (n, nscan, length, e2e, np.linalg.norm(p - p[0], axis=1).max()))
ok = n >= 0.9 * nscan and e2e < lim
print('[avia] RESULT: %s (end-to-end %.3f m, limit %.1f m)' % ('PASS' if ok else 'FAIL', e2e, lim))
sys.exit(0 if ok else 1)
PY

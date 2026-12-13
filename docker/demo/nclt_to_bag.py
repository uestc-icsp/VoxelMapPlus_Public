#!/usr/bin/env python3
"""Convert (a prefix of) an NCLT session to a rosbag that the Velodyne front-end of FAST-LIO and VoxelMap++ can read.

  nclt_to_bag.py <session_dir> <out.bag> [max_seconds] [min_range_m]

<session_dir> must contain velodyne_hits.bin (may be a truncated prefix of the stream) and ms25.csv
(see fetch_nclt.sh). Written topics:
  /velodyne_points  sensor_msgs/PointCloud2, fields x y z intensity time(float32, s since scan start) ring,
                    one message per 0.1 s of hits (stamp = first hit packet of the window)
  /imu/data         sensor_msgs/Imu from ms25.csv (accel m/s^2, gyro rad/s), clipped to the LiDAR span
Points closer than min_range_m (default 0.5 m) are dropped (2 m removes the robot's own body).
Points stay in the Velodyne frame; the Velodyne->body extrinsic goes into the node config.
"""
import struct
import sys
import numpy as np
import rosbag
import rospy
from sensor_msgs.msg import PointCloud2, PointField, Imu

sess, out = sys.argv[1], sys.argv[2]
max_sec = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9
min_range = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5

DT = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
               ('time', '<f4'), ('ring', '<u2'), ('pad', '<u2')])
FIELDS = [PointField('x', 0, 7, 1), PointField('y', 4, 7, 1), PointField('z', 8, 7, 1),
          PointField('intensity', 12, 7, 1), PointField('time', 16, 7, 1), PointField('ring', 20, 4, 1)]
HIT = np.dtype([('x', '<u2'), ('y', '<u2'), ('z', '<u2'), ('i', 'u1'), ('l', 'u1')])


def stamp(utime):
    return rospy.Time(utime // 1000000, (utime % 1000000) * 1000)


def write_scan(bag, chunks, t0):
    pts = np.concatenate([c[1] for c in chunks])
    tt = np.concatenate([np.full(len(c[1]), (c[0] - t0) * 1e-6, np.float32) for c in chunks])
    a = np.zeros(len(pts), DT)
    a['x'] = pts['x'] * 0.005 - 100.0
    a['y'] = pts['y'] * 0.005 - 100.0
    a['z'] = pts['z'] * 0.005 - 100.0
    a['intensity'] = pts['i']
    a['time'] = tt
    a['ring'] = pts['l']
    r = np.sqrt(a['x'] ** 2 + a['y'] ** 2 + a['z'] ** 2)
    a = a[r > min_range]
    m = PointCloud2()
    m.header.stamp = stamp(t0)
    m.header.frame_id = 'velodyne'
    m.height, m.width = 1, len(a)
    m.fields = FIELDS
    m.is_bigendian = False
    m.point_step = DT.itemsize
    m.row_step = DT.itemsize * len(a)
    m.is_dense = True
    m.data = a.tobytes()
    bag.write('/velodyne_points', m, m.header.stamp)


bag = rosbag.Bag(out, 'w')
f = open(sess + '/velodyne_hits.bin', 'rb')
first = None
scan_t0, chunks, nscan, last_t = None, [], 0, None
while True:
    hdr = f.read(24)
    if len(hdr) < 24:
        break
    magic = struct.unpack('<HHHH', hdr[:8])
    if magic != (44444,) * 4:
        sys.exit('bad magic at offset %d' % (f.tell() - 24))
    n, = struct.unpack('<I', hdr[8:12])
    utime, = struct.unpack('<Q', hdr[12:20])
    raw = f.read(8 * n)
    if len(raw) < 8 * n:
        break  # truncated prefix
    if first is None:
        first = utime
    if utime - first > max_sec * 1e6:
        break
    if scan_t0 is None:
        scan_t0 = utime
    if utime - scan_t0 >= 100000:
        write_scan(bag, chunks, scan_t0)
        nscan += 1
        scan_t0, chunks = utime, []
    chunks.append((utime, np.frombuffer(raw, HIT)))
    last_t = utime
print('lidar: %d scans, %.1f s' % (nscan, (last_t - first) * 1e-6))

nimu = 0
for line in open(sess + '/ms25.csv'):
    v = line.split(',')
    u = int(v[0])
    if u < first - 1000000 or u > last_t + 500000:
        continue
    m = Imu()
    m.header.stamp = stamp(u)
    m.header.frame_id = 'imu'
    m.orientation.w = 1.0
    m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, v[4:7])
    m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, v[7:10])
    bag.write('/imu/data', m, m.header.stamp)
    nimu += 1
bag.close()
print('imu: %d msgs -> %s' % (nimu, out))

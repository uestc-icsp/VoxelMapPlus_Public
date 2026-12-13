#!/usr/bin/env python3
"""Record a nav_msgs/Odometry topic to a TUM trajectory file: odom_to_tum.py <topic> <out.txt>"""
import sys

import rospy
from nav_msgs.msg import Odometry


def main():
    topic, out = sys.argv[1], sys.argv[2]
    with open(out, 'w') as f:
        def cb(m):
            p, q = m.pose.pose.position, m.pose.pose.orientation
            f.write('%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n'
                    % (m.header.stamp.to_sec(), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
            f.flush()
        rospy.init_node('odom_to_tum', anonymous=True)
        rospy.Subscriber(topic, Odometry, cb, queue_size=1000)
        rospy.spin()


if __name__ == '__main__':
    main()

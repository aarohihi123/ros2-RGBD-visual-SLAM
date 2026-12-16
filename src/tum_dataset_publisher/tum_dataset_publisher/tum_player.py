import time
from array import array
from pathlib import Path
from decimal import Decimal

import numpy as np
import open3d as o3d

import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Time
from sensor_msgs.msg import Image, CameraInfo, Imu


def read_list(path):
    records = []

    for line in path.read_text().splitlines():
        line = line.strip()

        if not line or line.startswith('#'):
            continue

        timestamp, filename = line.split()
        timestamp_ns = int(
            Decimal(timestamp) * 1_000_000_000
        )

        records.append((timestamp_ns, filename))

    return records


def read_accelerometer(path):
    records = []

    for line in path.read_text().splitlines():
        line = line.strip()

        if not line or line.startswith('#'):
            continue

        t, ax, ay, az = line.split()

        timestamp_ns = int(
            Decimal(t) * 1_000_000_000
        )

        records.append(
            (timestamp_ns, float(ax), float(ay), float(az))
        )

    return records


def make_stamp(timestamp_ns):
    stamp = Time()
    stamp.sec = timestamp_ns // 1_000_000_000
    stamp.nanosec = timestamp_ns % 1_000_000_000
    return stamp


class Player(Node):

    def __init__(self, folder):
        super().__init__('tum_player')

        self.folder = Path(folder).expanduser()

        self.declare_parameter('playback_speed', 1.0)
        self.speed = self.get_parameter(
            'playback_speed'
        ).value

        if self.speed <= 0:
            raise ValueError('Playback speed must be positive')

        rgb = read_list(
            self.folder / 'files' / 'rgb.txt'
        )

        depth = read_list(
            self.folder / 'files' / 'depth.txt'
        )

        self.pairs = []

        i, j = 0, 0

        while i < len(rgb) and j < len(depth):
            t, rgb_file = rgb[i]
            td, depth_file = depth[j]

            diff = t - td

            if abs(diff) <= 20_000_000:
                self.pairs.append(
                    (t, rgb_file, td, depth_file)
                )
                i += 1
                j += 1

            elif diff < 0:
                i += 1

            else:
                j += 1

        if not self.pairs:
            raise RuntimeError('No RGB-D pairs found')

        association_dir = Path.home() / 'ros2_ws/rgbd_associations'
        association_dir.mkdir(parents=True, exist_ok=True)

        np.save(
            association_dir / 'original_timestamps_ns.npy',
            np.asarray(
                [(t, td) for t, _, td, _ in self.pairs],
                dtype=np.int64
            )
        )

        self.i = 0

        self.rgb_pub = self.create_publisher(
            Image, '/camera/color', 10
        )

        self.depth_pub = self.create_publisher(
            Image, '/camera/depth', 10
        )

        self.info_pub = self.create_publisher(
            CameraInfo, '/camera/camera_info', 10
        )

        self.imu_pub = self.create_publisher(
            Imu, '/imu/data_raw', 100
        )

        self.imu_data = read_accelerometer(
            self.folder / 'files' / 'accelerometer.txt'
        )

        self.imu_i = 0

        self.first_timestamp = min(
            self.pairs[0][0],
            self.pairs[0][2],
            self.imu_data[0][0]
        )

        self.get_logger().info(
            f'Loaded {len(self.imu_data)} accelerometer samples'
        )
        self.start_time = time.monotonic()

        self.timer = self.create_timer(0.002, self.tick)

        self.get_logger().info(
            f'Playing {len(self.pairs)} RGB-D pairs '
            f'at {self.speed}x speed'
        )

    def to_msg(self, img, encoding, stamp):
        img = np.ascontiguousarray(img)

        msg = Image()
        msg.header.stamp = stamp
        msg.header.frame_id = 'camera'
        msg.height, msg.width = img.shape[:2]
        msg.encoding = encoding
        msg.is_bigendian = 0
        msg.step = img.strides[0]
        msg.data = array('B', img.tobytes())

        return msg

    def camera_info(self, stamp):
        msg = CameraInfo()

        msg.header.stamp = stamp
        msg.header.frame_id = 'camera'

        msg.width = 640
        msg.height = 480

        fx = 517.3
        fy = 516.5
        cx = 318.6
        cy = 255.3

        msg.distortion_model = 'plumb_bob'
        msg.d = [0.0] * 5

        msg.k = [
            fx, 0.0, cx,
            0.0, fy, cy,
            0.0, 0.0, 1.0
        ]

        msg.r = [
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0
        ]

        msg.p = [
            fx, 0.0, cx, 0.0,
            0.0, fy, cy, 0.0,
            0.0, 0.0, 1.0, 0.0
        ]

        return msg

    def publish_imu(self, record):
        t, ax, ay, az = record

        msg = Imu()

        msg.header.stamp = make_stamp(t)
        msg.header.frame_id = 'imu'

        msg.linear_acceleration.x = ax
        msg.linear_acceleration.y = ay
        msg.linear_acceleration.z = az

        msg.orientation_covariance[0] = -1.0
        msg.angular_velocity_covariance[0] = -1.0

        self.imu_pub.publish(msg)

    def tick(self):
        elapsed = time.monotonic() - self.start_time

        current_timestamp = self.first_timestamp + int(
            elapsed * self.speed * 1e9
        )

        imu_limit = current_timestamp

        if self.i < len(self.pairs):
            imu_limit = min(
                imu_limit, self.pairs[self.i][0]
            )

        while self.imu_i < len(self.imu_data):
            record = self.imu_data[self.imu_i]

            if record[0] > imu_limit:
                break

            self.publish_imu(record)
            self.imu_i += 1

        if self.i >= len(self.pairs):
            if self.imu_i >= len(self.imu_data):
                self.timer.cancel()
                self.get_logger().info(
                    'Dataset playback complete'
                )
            return

        t, rgb_file, td, depth_file = self.pairs[self.i]

        target_time = (
            (t - self.first_timestamp) / 1e9
        ) / self.speed

        elapsed = time.monotonic() - self.start_time

        if elapsed < target_time:
            return

        rgb = np.asarray(
            o3d.io.read_image(
                str(self.folder / rgb_file)
            )
        )

        depth = np.asarray(
            o3d.io.read_image(
                str(self.folder / depth_file)
            )
        )

        depth = depth.astype(np.float32) / 5000.0

        rgb_stamp = make_stamp(t)
        depth_stamp = make_stamp(t)

        self.rgb_pub.publish(
            self.to_msg(rgb, 'rgb8', rgb_stamp)
        )

        self.depth_pub.publish(
            self.to_msg(depth, '32FC1', depth_stamp)
        )

        self.info_pub.publish(
            self.camera_info(rgb_stamp)
        )

        self.i += 1


def main(args=None):
    rclpy.init(args=args)

    folder = (
        Path.home()
        / 'Downloads'
        / 'rgbd_dataset_freiburg1_xyz'
    )

    node = Player(folder)

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

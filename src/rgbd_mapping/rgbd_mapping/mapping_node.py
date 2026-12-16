import time
from pathlib import Path
from collections import OrderedDict

import numpy as np
import open3d as o3d

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, CameraInfo
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from nav_msgs.msg import Odometry
from std_msgs.msg import Header

from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation


def stamp_ns(msg):
    return (
        msg.header.stamp.sec * 1_000_000_000
        + msg.header.stamp.nanosec
    )


class RGBDMapping(Node):

    def __init__(self):

        super().__init__('rgbd_mapping')

        self.declare_parameter('voxel_size', 0.02)
        self.declare_parameter('frame_stride', 10)
        self.declare_parameter('pixel_stride', 2)
        self.declare_parameter('max_depth', 3.0)
        self.declare_parameter('min_depth', 0.2)

        self.voxel_size = float(
            self.get_parameter('voxel_size').value
        )

        self.frame_stride = int(
            self.get_parameter('frame_stride').value
        )

        self.pixel_stride = int(
            self.get_parameter('pixel_stride').value
        )

        self.max_depth = float(
            self.get_parameter('max_depth').value
        )

        self.min_depth = float(
            self.get_parameter('min_depth').value
        )

        if (
            self.voxel_size <= 0
            or self.frame_stride < 1
            or self.pixel_stride < 1
            or not 0 < self.min_depth < self.max_depth
        ):
            raise ValueError('Invalid mapping parameters')

        self.bridge = CvBridge()

        # Timestamp-indexed message buffers.
        self.rgb_buffer = OrderedDict()
        self.depth_buffer = OrderedDict()
        self.pose_buffer = OrderedDict()

        self.max_buffer = 60

        self.K = None
        self.image_size = None

        # Each voxel stores sums of XYZ, RGB and count.
        self.voxels = {}

        self.frame_index = 0
        self.integrated_frames = 0
        self.matched_frames = 0
        self.rejected_frames = 0

        self.last_processed = -1
        self.last_stamp = None

        self.buffer_evictions = {
            'rgb': 0,
            'depth': 0,
            'pose': 0
        }

        self.mapping_times = []

        self.rgb_sub = self.create_subscription(
            Image,
            '/camera/color',
            self.on_rgb,
            30
        )

        self.depth_sub = self.create_subscription(
            Image,
            '/camera/depth',
            self.on_depth,
            30
        )

        self.info_sub = self.create_subscription(
            CameraInfo,
            '/camera/camera_info',
            self.on_info,
            10
        )

        self.pose_sub = self.create_subscription(
            Odometry,
            '/eskf/odom',
            self.on_pose,
            100
        )

        self.map_pub = self.create_publisher(
            PointCloud2,
            '/map/points',
            1
        )

        # Publish map at most once per second.
        self.dirty = False

        self.timer = self.create_timer(
            1.0,
            self.publish_map
        )

        self.get_logger().info(
            'RGB-D mapping initialized'
        )

        self.get_logger().info(
            f'Voxel size: {self.voxel_size} m | '
            f'Frame stride: {self.frame_stride} | '
            f'Pixel stride: {self.pixel_stride}'
        )

    def on_info(self, msg):

        K = np.asarray(
            msg.k,
            dtype=np.float64
        ).reshape(3, 3)

        if K[0, 0] <= 0 or K[1, 1] <= 0:
            return

        self.K = K
        self.image_size = (msg.height, msg.width)

        self.try_process()

    def insert(self, buffer, msg, name):

        t = stamp_ns(msg)

        if t <= self.last_processed:
            return

        buffer[t] = msg

        while len(buffer) > self.max_buffer:

            buffer.popitem(last=False)

            self.buffer_evictions[name] += 1

    def on_rgb(self, msg):

        self.insert(self.rgb_buffer, msg, 'rgb')
        self.try_process()

    def on_depth(self, msg):

        self.insert(self.depth_buffer, msg, 'depth')
        self.try_process()

    def on_pose(self, msg):

        self.insert(self.pose_buffer, msg, 'pose')
        self.try_process()

    def try_process(self):

        if self.K is None:
            return

        common = sorted(
            self.rgb_buffer.keys()
            & self.depth_buffer.keys()
            & self.pose_buffer.keys()
        )

        for t in common:

            rgb = self.rgb_buffer.pop(t)
            depth = self.depth_buffer.pop(t)
            pose = self.pose_buffer.pop(t)

            if t <= self.last_processed:
                continue

            self.last_processed = t

            self.matched_frames += 1

            index = self.frame_index
            self.frame_index += 1

            if index % self.frame_stride != 0:
                continue

            self.integrate(rgb, depth, pose)

    def integrate(self, rgb_msg, depth_msg, odom):

        start = time.perf_counter()

        if odom.header.frame_id != 'odom':

            self.rejected_frames += 1
            return

        rgb = self.bridge.imgmsg_to_cv2(
            rgb_msg,
            desired_encoding='rgb8'
        )

        depth = self.bridge.imgmsg_to_cv2(
            depth_msg,
            desired_encoding='32FC1'
        )

        if (
            rgb.shape[:2] != depth.shape
            or depth.shape != self.image_size
        ):
            self.rejected_frames += 1
            return

        h, w = depth.shape

        fx = self.K[0, 0]
        fy = self.K[1, 1]
        cx = self.K[0, 2]
        cy = self.K[1, 2]

        stride = self.pixel_stride

        v, u = np.mgrid[
            0:h:stride,
            0:w:stride
        ]

        z = depth[::stride, ::stride]

        colors = rgb[::stride, ::stride]

        valid = (
            np.isfinite(z)
            & (z >= self.min_depth)
            & (z <= self.max_depth)
        )

        z = z[valid].astype(np.float64)

        if len(z) == 0:
            self.rejected_frames += 1
            return

        x = (u[valid] - cx) * z / fx
        y = (v[valid] - cy) * z / fy

        points = np.column_stack((x, y, z))

        colors = (
            colors[valid].astype(np.float64) / 255.0
        )

        p = odom.pose.pose.position
        q = odom.pose.pose.orientation

        translation = np.array([
            p.x, p.y, p.z
        ])

        quaternion = np.array([
            q.x, q.y, q.z, q.w
        ])

        if (
            not np.all(np.isfinite(translation))
            or not np.all(np.isfinite(quaternion))
            or np.linalg.norm(quaternion) < 1e-8
        ):
            self.rejected_frames += 1
            return

        R = Rotation.from_quat(
            quaternion
        ).as_matrix()

        # Camera optical coordinates -> odom.
        world_points = points @ R.T + translation

        self.update_voxels(world_points, colors)

        self.integrated_frames += 1

        self.last_stamp = odom.header.stamp
        self.dirty = True

        elapsed = (
            time.perf_counter() - start
        ) * 1000.0

        self.mapping_times.append(elapsed)

        if self.integrated_frames % 10 == 0:

            self.get_logger().info(
                f'Integrated: {self.integrated_frames} | '
                f'Voxels: {len(self.voxels)} | '
                f'Integration: {elapsed:.1f} ms'
            )

    def update_voxels(self, points, colors):

        keys = np.floor(
            points / self.voxel_size
        ).astype(np.int64)

        unique, inverse = np.unique(
            keys,
            axis=0,
            return_inverse=True
        )

        counts = np.bincount(
            inverse,
            minlength=len(unique)
        )

        values = np.column_stack(
            (points, colors)
        )

        sums = np.zeros(
            (len(unique), 6),
            dtype=np.float64
        )

        np.add.at(sums, inverse, values)

        for key, value, count in zip(
            unique, sums, counts
        ):

            k = tuple(key)

            if k in self.voxels:

                self.voxels[k][:6] += value
                self.voxels[k][6] += count

            else:

                self.voxels[k] = np.append(
                    value,
                    float(count)
                )

    def map_arrays(self):

        if not self.voxels:

            return (
                np.empty((0, 3)),
                np.empty((0, 3))
            )

        data = np.asarray(
            list(self.voxels.values())
        )

        points = data[:, :3] / data[:, 6:7]

        colors = data[:, 3:6] / data[:, 6:7]

        return points, np.clip(colors, 0, 1)

    def publish_map(self):

        if not self.dirty or self.last_stamp is None:
            return

        points, colors = self.map_arrays()

        if len(points) == 0:
            return

        rgb = np.rint(
            colors * 255
        ).astype(np.uint32)

        packed = (
            (rgb[:, 0] << 16)
            | (rgb[:, 1] << 8)
            | rgb[:, 2]
        )

        cloud = np.empty(
            len(points),
            dtype=[
                ('x', '<f4'),
                ('y', '<f4'),
                ('z', '<f4'),
                ('rgb', '<f4')
            ]
        )

        cloud['x'] = points[:, 0]
        cloud['y'] = points[:, 1]
        cloud['z'] = points[:, 2]

        cloud['rgb'] = packed.astype(
            '<u4'
        ).view('<f4')

        header = Header()

        header.frame_id = 'odom'
        header.stamp = self.last_stamp

        fields = [
            PointField(
                name=name,
                offset=i * 4,
                datatype=PointField.FLOAT32,
                count=1
            )
            for i, name in enumerate(
                ['x', 'y', 'z', 'rgb']
            )
        ]

        msg = point_cloud2.create_cloud(
            header,
            fields,
            cloud
        )

        self.map_pub.publish(msg)

        self.dirty = False

    def save_map(self):

        print('\n========== MAPPING REPORT ==========')

        print('Matched RGB-D-pose frames:',
              self.matched_frames)

        print('Integrated frames:',
              self.integrated_frames)

        print('Rejected frames:',
              self.rejected_frames)

        print('Buffer evictions:',
              self.buffer_evictions)

        print('Pending RGB:', len(self.rgb_buffer))
        print('Pending depth:', len(self.depth_buffer))
        print('Pending poses:', len(self.pose_buffer))

        print('Global voxels:', len(self.voxels))

        if self.mapping_times:

            times = np.asarray(self.mapping_times)

            print('Mean integration (ms):',
                  np.mean(times))

            print('P95 integration (ms):',
                  np.percentile(times, 95))

            print('Max integration (ms):',
                  np.max(times))

        points, colors = self.map_arrays()

        if len(points) == 0:

            print('No map generated')
            return

        cloud = o3d.geometry.PointCloud()

        cloud.points = o3d.utility.Vector3dVector(
            points
        )

        cloud.colors = o3d.utility.Vector3dVector(
            colors
        )

        output = (
            Path.home()
            / 'ros2_ws'
            / 'mapping_results'
        )

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = (
            output / f'environment_{time.time_ns()}.ply'
        )

        success = o3d.io.write_point_cloud(
            str(filename),
            cloud
        )

        print('Map saved:', success)

        if success:
            print('Output:', filename)


def main(args=None):

    rclpy.init(args=args)

    node = RGBDMapping()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.save_map()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':

    main()

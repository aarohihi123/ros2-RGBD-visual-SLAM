import numpy as np
import time
from collections import defaultdict, Counter
from pathlib import Path as FilePath
import open3d as o3d
import cv2
import rclpy
import message_filters

from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, TransformStamped
from tf2_ros import TransformBroadcaster
from scipy.spatial.transform import Rotation


class RGBDVisualOdometryOptimized(Node):

    def __init__(self):
        super().__init__('rgbd_vo_optimized_node')

        self.bridge = CvBridge()

        self.odom_pub = self.create_publisher(
            Odometry, '/vo/odom', 10
        )

        self.path_pub = self.create_publisher(
            Path, '/vo/path', 10
        )

        self.tf_broadcaster = TransformBroadcaster(self)

        self.path = Path()
        self.path.header.frame_id = 'odom'

        # Original camera intrinsics
        self.width = 320
        self.height = 240

        sx = self.width / 640.0
        sy = self.height / 480.0

        self.K = o3d.camera.PinholeCameraIntrinsic(
            self.width,
            self.height,
            517.3 * sx,
            516.5 * sy,
            (318.6 + 0.5) * sx - 0.5,
            (255.3 + 0.5) * sy - 0.5
        )

        # Original odometry configuration
        self.option = o3d.pipelines.odometry.OdometryOption()

        self.option.iteration_number_per_pyramid_level = (
            o3d.utility.IntVector([5, 3, 1])
        )

        self.jacobian = (
            o3d.pipelines.odometry
            .RGBDOdometryJacobianFromHybridTerm()
        )

        # Initialize pose and previous frame
        self.T_world_camera = np.eye(4)
        self.previous_rgbd = None
        self.previous_motion = np.eye(4)

        self.information_matrices = []
        self.initial_transformations = []

        self.estimated_poses = []
        self.relative_transformations = []
        self.rgb_timestamps = []
        self.depth_timestamps = []
        self.success_flags = []

        self.profile = defaultdict(list)

        self.rgb_received = []
        self.depth_received = []

        self.rgb_matched = []
        self.depth_matched = []

        self.profile_start = time.perf_counter()

        self.frame_count = 0
        self.success_count = 0
        self.failure_count = 0

        # Subscribe to RGB and depth
        self.rgb_sub = message_filters.Subscriber(
            self, Image, '/camera/color'
        )

        self.depth_sub = message_filters.Subscriber(
            self, Image, '/camera/depth'
        )

        self.rgb_sub.registerCallback(self.count_rgb)
        self.depth_sub.registerCallback(self.count_depth)

        # Synchronize RGB and depth timestamps
        self.sync = message_filters.TimeSynchronizer(
            [self.rgb_sub, self.depth_sub],
            queue_size=30
        )

        self.sync.registerCallback(self.profiled_callback)

        self.get_logger().info(
            'Optimized RGB-D VO ready: 320x240, [5,3,1], previous motion'
        )

    @staticmethod
    def stamp_ns(msg):
        stamp = msg.header.stamp
        return stamp.sec * 10**9 + stamp.nanosec

    def count_rgb(self, msg):
        self.rgb_received.append(self.stamp_ns(msg))

    def count_depth(self, msg):
        self.depth_received.append(self.stamp_ns(msg))

    def profiled_callback(self, rgb_msg, depth_msg):
        start = time.perf_counter_ns()

        self.rgb_matched.append(self.stamp_ns(rgb_msg))
        self.depth_matched.append(self.stamp_ns(depth_msg))

        try:
            self.rgbd_callback(rgb_msg, depth_msg)
        finally:
            self.profile['total_callback'].append(
                (time.perf_counter_ns() - start) * 1e-6
            )

    def profile_report(self):

        print('\\n========== VO PERFORMANCE ==========')

        rgb_unmatched = (
            Counter(self.rgb_received)
            - Counter(self.rgb_matched)
        )

        depth_unmatched = (
            Counter(self.depth_received)
            - Counter(self.depth_matched)
        )

        print('RGB received:', len(self.rgb_received))
        print('Depth received:', len(self.depth_received))
        print('RGB matched:', len(self.rgb_matched))
        print('Depth matched:', len(self.depth_matched))

        print(
            'RGB not matched:',
            sum(rgb_unmatched.values())
        )

        print(
            'Depth not matched:',
            sum(depth_unmatched.values())
        )

        print('Expected RGB-D pairs: 797')

        print(
            'Missing RGB arrivals:',
            797 - len(self.rgb_received)
        )

        print(
            'Missing depth arrivals:',
            797 - len(self.depth_received)
        )

        print('\\n========== TIMING (ms) ==========')

        print(
            f"{'Stage':24s}"
            f"{'Count':>8s}"
            f"{'Mean':>10s}"
            f"{'Median':>10s}"
            f"{'P95':>10s}"
            f"{'Max':>10s}"
        )

        for name, values in self.profile.items():

            a = np.asarray(values)

            if not len(a):
                continue

            print(
                f"{name:24s}"
                f"{len(a):8d}"
                f"{np.mean(a):10.3f}"
                f"{np.median(a):10.3f}"
                f"{np.percentile(a,95):10.3f}"
                f"{np.max(a):10.3f}"
            )

        if self.rgb_matched:

            dt = np.abs(
                np.asarray(self.rgb_matched, dtype=np.int64)
                - np.asarray(self.depth_matched, dtype=np.int64)
            ) * 1e-6

            print('\\n========== SYNCHRONIZATION ==========')
            print('Mean RGB-depth offset (ms):', np.mean(dt))
            print('Max RGB-depth offset (ms):', np.max(dt))

        elapsed = time.perf_counter() - self.profile_start

        print('\\nNode lifetime (s):', elapsed)

        output = (
            FilePath.home()
            / 'ros2_ws'
            / 'vo_profiling_optimized'
        )

        output.mkdir(parents=True, exist_ok=True)

        filename = output / (
            f'profile_{time.time_ns()}.npz'
        )

        np.savez(
            filename,
            rgb_received_ns=np.asarray(
                self.rgb_received, dtype=np.int64
            ),
            depth_received_ns=np.asarray(
                self.depth_received, dtype=np.int64
            ),
            rgb_matched_ns=np.asarray(
                self.rgb_matched, dtype=np.int64
            ),
            depth_matched_ns=np.asarray(
                self.depth_matched, dtype=np.int64
            ),
            **{
                name: np.asarray(values)
                for name, values in self.profile.items()
            }
        )

        print('Profile saved:', filename)

    def save_results(self):

        if len(self.estimated_poses) != 797:
            print('Incomplete run; results not overwritten')
            print('Received:', len(self.estimated_poses))
            return


        folder = FilePath.home() / 'ros2_ws' / 'vo_results_optimized'
        folder.mkdir(parents=True, exist_ok=True)

        np.save(
            folder / 'estimated_poses.npy',
            np.asarray(self.estimated_poses).reshape(-1, 4, 4)
        )

        np.save(
            folder / 'relative_transformations.npy',
            np.asarray(self.relative_transformations).reshape(-1, 4, 4)
        )

        np.save(
            folder / 'rgb_timestamps.npy',
            np.asarray(self.rgb_timestamps)
        )

        np.save(
            folder / 'depth_timestamps.npy',
            np.asarray(self.depth_timestamps)
        )

        np.save(
            folder / 'success_flags.npy',
            np.asarray(self.success_flags, dtype=bool)
        )

        np.save(
            folder / 'information_matrices.npy',
            np.asarray(
                self.information_matrices
            ).reshape(-1, 6, 6)
        )

        np.save(
            folder / 'initial_transformations.npy',
            np.asarray(
                self.initial_transformations
            ).reshape(-1, 4, 4)
        )

        np.save(
            folder / 'rgb_timestamps_ns.npy',
            np.asarray(
                self.rgb_matched, dtype=np.int64
            )
        )

        np.save(
            folder / 'depth_timestamps_ns.npy',
            np.asarray(
                self.depth_matched, dtype=np.int64
            )
        )

        np.save(
            folder / 'intrinsic_matrix.npy',
            np.asarray(self.K.intrinsic_matrix)
        )

        print('Results saved to:', folder)

    def publish_pose(self, stamp):

        self.estimated_poses.append(
            self.T_world_camera.copy()
        )

        self.rgb_timestamps.append(
            stamp.sec + stamp.nanosec * 1e-9
        )


        position = self.T_world_camera[:3, 3]

        quaternion = Rotation.from_matrix(
            self.T_world_camera[:3, :3]
        ).as_quat()

        # Current camera pose
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = 'odom'

        pose.pose.position.x = float(position[0])
        pose.pose.position.y = float(position[1])
        pose.pose.position.z = float(position[2])

        pose.pose.orientation.x = float(quaternion[0])
        pose.pose.orientation.y = float(quaternion[1])
        pose.pose.orientation.z = float(quaternion[2])
        pose.pose.orientation.w = float(quaternion[3])

        # Publish odometry
        odom = Odometry()
        odom.header = pose.header
        odom.child_frame_id = 'camera'
        odom.pose.pose = pose.pose

        start = time.perf_counter_ns()

        self.odom_pub.publish(odom)

        self.profile['odom_publish'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        # Publish complete trajectory
        self.path.header.stamp = stamp
        self.path.poses.append(pose)

        start = time.perf_counter_ns()

        self.path_pub.publish(self.path)

        self.profile['path_publish'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        # Broadcast camera-to-world transform
        tf = TransformStamped()
        tf.header = pose.header
        tf.child_frame_id = 'camera'

        tf.transform.translation.x = float(position[0])
        tf.transform.translation.y = float(position[1])
        tf.transform.translation.z = float(position[2])

        tf.transform.rotation = pose.pose.orientation

        start = time.perf_counter_ns()

        self.tf_broadcaster.sendTransform(tf)

        self.profile['tf_publish'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

    def create_rgbd(self, rgb_msg, depth_msg):

        start = time.perf_counter_ns()

        color = self.bridge.imgmsg_to_cv2(
            rgb_msg, desired_encoding='rgb8'
        )

        depth = self.bridge.imgmsg_to_cv2(
            depth_msg, desired_encoding='32FC1'
        )

        self.profile['cv_bridge'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        start = time.perf_counter_ns()

        if color.shape[:2] != (480, 640):
            raise ValueError(
                f"Unexpected RGB shape: {color.shape}"
            )

        if depth.shape != (480, 640):
            raise ValueError(
                f"Unexpected depth shape: {depth.shape}"
            )

        start = time.perf_counter_ns()

        color = cv2.resize(
            color,
            (self.width, self.height),
            interpolation=cv2.INTER_AREA
        )

        self.profile['rgb_resize'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        start = time.perf_counter_ns()

        depth = cv2.resize(
            depth,
            (self.width, self.height),
            interpolation=cv2.INTER_NEAREST_EXACT
        )

        self.profile['depth_resize'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        start = time.perf_counter_ns()

        color_o3d = o3d.geometry.Image(
            np.ascontiguousarray(color)
        )

        depth_o3d = o3d.geometry.Image(
            np.ascontiguousarray(depth)
        )

        self.profile['o3d_image_construction'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        start = time.perf_counter_ns()

        result = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=1.0,
            depth_trunc=3.0,
            convert_rgb_to_intensity=True
        )

        self.profile['rgbd_construction'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        return result

    def rgbd_callback(self, rgb_msg, depth_msg):

        current_rgbd = self.create_rgbd(
            rgb_msg, depth_msg
        )

        self.frame_count += 1

        stamp = depth_msg.header.stamp

        self.depth_timestamps.append(
            stamp.sec + stamp.nanosec * 1e-9
        )

        # First frame: initialize
        if self.previous_rgbd is None:

            self.previous_rgbd = current_rgbd
            self.publish_pose(rgb_msg.header.stamp)

            self.get_logger().info(
                'First RGB-D frame received'
            )

            return

        # Original Open3D odometry algorithm
        start = time.perf_counter_ns()

        success, trans, info = (
            o3d.pipelines.odometry.compute_rgbd_odometry(
                self.previous_rgbd,
                current_rgbd,
                self.K,
                self.previous_motion.copy(),
                self.jacobian,
                self.option
            )
        )

        self.profile['open3d_odometry'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        self.initial_transformations.append(
            self.previous_motion.copy()
        )

        self.information_matrices.append(
            info.copy()
        )

        self.relative_transformations.append(trans.copy())
        self.success_flags.append(bool(success))

        start = time.perf_counter_ns()

        if success:

            self.T_world_camera = (
                self.T_world_camera @ np.linalg.inv(trans)
            )

            self.success_count += 1
            self.previous_motion = trans.copy()

        else:

            self.failure_count += 1
            self.previous_motion = np.eye(4)

            self.get_logger().warning(
                f'Odometry failed at frame {self.frame_count}'
            )

        self.profile['pose_accumulation'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        self.previous_rgbd = current_rgbd
        self.publish_pose(rgb_msg.header.stamp)

        if self.frame_count % 50 == 0:

            position = self.T_world_camera[:3, 3]

            self.get_logger().info(
                f'Frame: {self.frame_count} | '
                f'Success: {self.success_count} | '
                f'Failed: {self.failure_count} | '
                f'Position: {position}'
            )


def main(args=None):

    rclpy.init(args=args)
    node = RGBDVisualOdometryOptimized()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        print('\n========== VO REPORT ==========')
        print('Frames received:', node.frame_count)
        print('Successful:', node.success_count)
        print('Failed:', node.failure_count)
        print('Final camera pose:')
        print(node.T_world_camera)

        node.profile_report()
        node.save_results()

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

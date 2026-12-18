
import time
from pathlib import Path

import numpy as np
import open3d as o3d

import rclpy
from sensor_msgs.msg import PointCloud2
from scipy.spatial.transform import Rotation

from .mapping_node import RGBDMapping


class TSDFMapping(RGBDMapping):

    def __init__(self):

        # Reuse existing ROS2 mapping infrastructure.
        super().__init__()

        self.declare_parameter('sdf_trunc', 0.06)

        self.sdf_trunc = float(
            self.get_parameter('sdf_trunc').value
        )

        if self.sdf_trunc <= 0:
            raise ValueError('Invalid SDF truncation')

        self.declare_parameter('volume_length', 4.0)
        self.declare_parameter('origin_x', -2.0)
        self.declare_parameter('origin_y', -2.0)
        self.declare_parameter('origin_z', -0.5)

        self.volume_length = float(
            self.get_parameter('volume_length').value
        )

        self.volume_origin = np.array([
            float(self.get_parameter('origin_x').value),
            float(self.get_parameter('origin_y').value),
            float(self.get_parameter('origin_z').value)
        ])

        if self.volume_length <= 0:
            raise ValueError('Invalid volume length')

        self.volume_resolution = int(round(
            self.volume_length / self.voxel_size
        ))

        if self.volume_resolution < 1:
            raise ValueError('Invalid volume resolution')

        if not np.isclose(
            self.volume_length / self.volume_resolution,
            self.voxel_size
        ):
            raise ValueError(
                'Volume length must be divisible by voxel size'
            )

        # Initialize uniform TSDF volume.
        self.volume = (
            o3d.pipelines.integration.UniformTSDFVolume(
                length=self.volume_length,
                resolution=self.volume_resolution,
                origin=self.volume_origin,
                sdf_trunc=self.sdf_trunc,
                color_type=(
                    o3d.pipelines.integration
                    .TSDFVolumeColorType.RGB8
                )
            )
        )

        # Use a separate topic from the original mapper.
        self.destroy_publisher(self.map_pub)

        self.map_pub = self.create_publisher(
            PointCloud2,
            '/tsdf/points',
            1
        )

        self.extraction_times = []

        self.get_logger().info(
            'Uniform TSDF mapping initialized'
        )

        self.get_logger().info(
            f'Voxel size: {self.voxel_size} m | '
            f'SDF truncation: {self.sdf_trunc} m | '
            f'Frame stride: {self.frame_stride}'
        )

    def integrate(self, rgb_msg, depth_msg, odom):

        start = time.perf_counter()

        if odom.header.frame_id != 'odom':
            self.rejected_frames += 1
            return

        # Convert ROS images into NumPy arrays.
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

        # Remove invalid depth measurements.
        depth = np.array(
            depth,
            dtype=np.float32,
            copy=True
        )

        valid = (
            np.isfinite(depth)
            & (depth >= self.min_depth)
            & (depth <= self.max_depth)
        )

        if not np.any(valid):
            self.rejected_frames += 1
            return

        depth[~valid] = 0.0

        h, w = depth.shape

        # Camera intrinsics.
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            w,
            h,
            self.K[0, 0],
            self.K[1, 1],
            self.K[0, 2],
            self.K[1, 2]
        )

        # Extract fused camera pose.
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

        # Camera-to-world transformation.
        T_wc = np.eye(4)

        T_wc[:3, :3] = R
        T_wc[:3, 3] = translation

        # Open3D requires world-to-camera.
        T_cw = np.linalg.inv(T_wc)

        # Convert NumPy arrays into Open3D images.
        color_image = o3d.geometry.Image(
            np.ascontiguousarray(rgb)
        )

        depth_image = o3d.geometry.Image(
            np.ascontiguousarray(depth)
        )

        # Published depth is already in metres.
        rgbd = (
            o3d.geometry.RGBDImage
            .create_from_color_and_depth(
                color_image,
                depth_image,
                depth_scale=1.0,
                depth_trunc=self.max_depth,
                convert_rgb_to_intensity=False
            )
        )

        # Integrate observation into TSDF volume.
        self.volume.integrate(
            rgbd,
            intrinsic,
            T_cw
        )

        self.integrated_frames += 1

        self.last_stamp = odom.header.stamp
        self.dirty = True

        elapsed = (
            time.perf_counter() - start
        ) * 1000.0

        self.mapping_times.append(elapsed)

        if self.integrated_frames % 10 == 0:

            self.get_logger().info(
                f'TSDF integrated: '
                f'{self.integrated_frames} | '
                f'Integration: {elapsed:.1f} ms'
            )

    def map_arrays(self):

        # Extract TSDF surface for RViz visualization.
        start = time.perf_counter()

        cloud = self.volume.extract_point_cloud()

        points = np.asarray(cloud.points)
        colors = np.asarray(cloud.colors)

        elapsed = (
            time.perf_counter() - start
        ) * 1000.0

        self.extraction_times.append(elapsed)

        return points, np.clip(colors, 0, 1)

    def save_map(self):

        print('\n========== TSDF REPORT ==========')

        print(
            'Matched RGB-D-pose frames:',
            self.matched_frames
        )

        print(
            'Integrated frames:',
            self.integrated_frames
        )

        print(
            'Rejected frames:',
            self.rejected_frames
        )

        print('Buffer evictions:', self.buffer_evictions)

        print('Pending RGB:', len(self.rgb_buffer))
        print('Pending depth:', len(self.depth_buffer))
        print('Pending poses:', len(self.pose_buffer))

        print('Volume length (m):', self.volume_length)
        print('Volume origin:', self.volume_origin)
        print('Volume resolution:', self.volume_resolution)
        print('Total voxels:', self.volume_resolution ** 3)
        print('Voxel size (m):', self.voxel_size)
        print('SDF truncation (m):', self.sdf_trunc)

        if self.mapping_times:

            times = np.asarray(self.mapping_times)

            print(
                'Mean integration (ms):',
                np.mean(times)
            )

            print(
                'P95 integration (ms):',
                np.percentile(times, 95)
            )

            print(
                'Max integration (ms):',
                np.max(times)
            )

        if self.extraction_times:

            print(
                'Mean live extraction (ms):',
                np.mean(self.extraction_times)
            )

        if self.integrated_frames == 0:
            print('No TSDF volume generated')
            return

        print('\nExtracting final TSDF surfaces...')

        start = time.perf_counter()

        cloud = self.volume.extract_point_cloud()

        mesh = self.volume.extract_triangle_mesh()

        mesh.compute_vertex_normals()

        print(
            'Final extraction (ms):',
            (time.perf_counter() - start) * 1000.0
        )

        print('Surface points:', len(cloud.points))
        print('Mesh vertices:', len(mesh.vertices))
        print('Mesh triangles:', len(mesh.triangles))

        output = (
            Path.home()
            / 'ros2_ws'
            / 'tsdf_results'
        )

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        run_id = time.time_ns()

        cloud_path = (
            output / f'tsdf_cloud_{run_id}.ply'
        )

        mesh_path = (
            output / f'tsdf_mesh_{run_id}.ply'
        )

        cloud_success = False
        mesh_success = False

        if len(cloud.points) > 0:

            cloud_success = o3d.io.write_point_cloud(
                str(cloud_path),
                cloud
            )

        if len(mesh.triangles) > 0:

            mesh_success = o3d.io.write_triangle_mesh(
                str(mesh_path),
                mesh
            )

        print('Point cloud saved:', cloud_success)
        print('Mesh saved:', mesh_success)

        if cloud_success:
            print('Point cloud:', cloud_path)

        if mesh_success:
            print('Mesh:', mesh_path)


def main(args=None):

    rclpy.init(args=args)

    node = TSDFMapping()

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



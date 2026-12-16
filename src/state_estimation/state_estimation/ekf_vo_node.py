import numpy as np
import rclpy

from pathlib import Path as FilePath
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation


class VOKalmanFilter(Node):

    def __init__(self):

        super().__init__('ekf_vo_node')

        # Original filter parameters
        self.x = np.zeros(6)

        self.P = np.diag([
            0.01, 0.01, 0.01,
            0.1, 0.1, 0.1
        ])

        self.H = np.zeros((3, 6))
        self.H[:3, :3] = np.eye(3)

        self.R = np.eye(3) * 0.03**2
        self.acceleration_std = 2.0

        self.first_msg = None
        self.previous_time = None
        self.initialized = False

        # Storage
        self.states = []
        self.covariances = []
        self.poses = []
        self.timestamps = []

        # ROS2 interfaces
        self.odom_pub = self.create_publisher(
            Odometry, '/ekf_vo/odom', 10
        )

        self.path_pub = self.create_publisher(
            Path, '/ekf_vo/path', 10
        )

        self.path = Path()
        self.path.header.frame_id = 'odom'

        self.sub = self.create_subscription(
            Odometry, '/vo/odom',
            self.callback, 100
        )

        self.get_logger().info('VO-only EKF ready')

    def timestamp(self, msg):

        stamp = msg.header.stamp
        return stamp.sec + stamp.nanosec * 1e-9

    def position(self, msg):

        p = msg.pose.pose.position
        return np.array([p.x, p.y, p.z])

    def callback(self, msg):

        t = self.timestamp(msg)
        z = self.position(msg)

        # Buffer first measurement
        if self.first_msg is None:

            self.first_msg = msg
            self.previous_time = t

            return

        dt = t - self.previous_time

        if dt <= 0:

            self.get_logger().warning(
                'Non-positive dt; skipping measurement'
            )

            return

        # Original two-frame initialization
        if not self.initialized:

            self.x[:3] = self.position(self.first_msg)

            self.x[3:] = (
                z - self.x[:3]
            ) / dt

            self.initialized = True

            self.publish_state(self.first_msg)

            self.get_logger().info(
                'EKF initialized'
            )

        # ==================================
        # PREDICTION
        # ==================================

        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt

        Q = np.zeros((6, 6))

        Q[:3, :3] = np.eye(3) * dt**4 / 4
        Q[:3, 3:] = np.eye(3) * dt**3 / 2
        Q[3:, :3] = np.eye(3) * dt**3 / 2
        Q[3:, 3:] = np.eye(3) * dt**2

        Q *= self.acceleration_std**2

        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q

        # ==================================
        # MEASUREMENT UPDATE
        # ==================================

        y = z - self.H @ x_pred

        S = self.H @ P_pred @ self.H.T + self.R

        K = np.linalg.solve(
            S, (P_pred @ self.H.T).T
        ).T

        self.x = x_pred + K @ y

        # Joseph covariance update
        I = np.eye(6)
        A = I - K @ self.H

        self.P = (
            A @ P_pred @ A.T
            + K @ self.R @ K.T
        )

        self.previous_time = t

        self.publish_state(msg)

        if len(self.states) % 100 == 0:

            self.get_logger().info(
                f'States: {len(self.states)} | '
                f'Position: {self.x[:3]}'
            )

    def publish_state(self, msg):

        # Preserve original VO orientation
        q = msg.pose.pose.orientation

        R_vo = Rotation.from_quat([
            q.x, q.y, q.z, q.w
        ]).as_matrix()

        T = np.eye(4)
        T[:3, :3] = R_vo
        T[:3, 3] = self.x[:3]

        # Save filter outputs
        self.states.append(self.x.copy())
        self.covariances.append(self.P.copy())
        self.poses.append(T)
        self.timestamps.append(self.timestamp(msg))

        # Filtered pose
        pose = PoseStamped()
        pose.header = msg.header

        pose.pose.position.x = float(self.x[0])
        pose.pose.position.y = float(self.x[1])
        pose.pose.position.z = float(self.x[2])

        pose.pose.orientation = q

        # Publish odometry
        odom = Odometry()
        odom.header = msg.header
        odom.child_frame_id = msg.child_frame_id
        odom.pose.pose = pose.pose

        # Velocity expressed in camera frame
        velocity = R_vo.T @ self.x[3:]

        odom.twist.twist.linear.x = float(velocity[0])
        odom.twist.twist.linear.y = float(velocity[1])
        odom.twist.twist.linear.z = float(velocity[2])

        # Position covariance in odom frame
        pose_cov = np.zeros((6, 6))
        pose_cov[:3, :3] = self.P[:3, :3]

        # Orientation uncertainty not estimated
        pose_cov[3:, 3:] = np.eye(3) * 1e6

        odom.pose.covariance = pose_cov.ravel().tolist()

        # Velocity covariance in camera frame
        twist_cov = np.zeros((6, 6))

        twist_cov[:3, :3] = (
            R_vo.T @ self.P[3:, 3:] @ R_vo
        )

        twist_cov[3:, 3:] = np.eye(3) * 1e6

        odom.twist.covariance = twist_cov.ravel().tolist()

        self.odom_pub.publish(odom)

        # Publish trajectory
        self.path.header.stamp = msg.header.stamp
        self.path.poses.append(pose)

        self.path_pub.publish(self.path)

    def save_results(self):

        if len(self.states) != 797:
            print('Incomplete run; results not overwritten')
            print('Received:', len(self.states))
            return


        if not self.states:
            print('No EKF states to save')
            return

        folder = FilePath.home() / 'ros2_ws/ekf_vo_results'
        folder.mkdir(parents=True, exist_ok=True)

        np.save(folder / 'ekf_states.npy', self.states)

        np.save(
            folder / 'ekf_covariances.npy',
            self.covariances
        )

        np.save(folder / 'ekf_poses.npy', self.poses)

        np.save(
            folder / 'rgb_timestamps.npy',
            self.timestamps
        )

        print('\n========== EKF REPORT ==========')
        print('Number of states:', len(self.states))
        print('First state:', self.states[0])
        print('Last state:', self.states[-1])

        print(
            'Final position variance:',
            np.diag(self.covariances[-1])[:3]
        )

        print('Results saved to:', folder)


def main(args=None):

    rclpy.init(args=args)
    node = VOKalmanFilter()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.save_results()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

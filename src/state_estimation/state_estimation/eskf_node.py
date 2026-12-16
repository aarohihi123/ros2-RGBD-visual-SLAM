"""VO-triggered buffered accelerometer ESKF. No ground truth input."""
from collections import deque
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry, Path as PathMsg
from geometry_msgs.msg import PoseStamped
from .eskf_core import State, propagate, process_covariance, update, skew


def stamp_ns(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


class EskfNode(Node):
    def __init__(self):
        super().__init__('eskf')
        default = Path.home() / 'Downloads/rgbd_dataset_freiburg1_xyz/files/imu_calibration/integrated_calibration_candidate.npz'
        self.declare_parameter('calibration_file', str(default))
        self.declare_parameter('output_file', str(Path.home() / 'ros2_ws/eskf_ros_results/results.npz'))
        with np.load(self.get_parameter('calibration_file').value) as d:
            self.Rsc, self.b, self.g = d['R_sc'], d['bias'], d['gravity']
            self.offset = round(float(d['delta']) * 1e9)
        self.I = np.eye(3)
        self.Sa = np.diag(np.array([.10,.14,.15])**2)*.005 + .3**2*self.I
        self.Sb = .01**2*self.I
        self.Sangle = np.deg2rad(10.)**2*self.I
        self.V = np.diag(np.repeat([.03**2,np.deg2rad(1.)**2],3))
        self.P = np.diag(np.repeat([.1**2,.5**2,np.deg2rad(1.)**2,.5**2],3))
        self.imu = deque(); self.vo = deque(); self.held = None
        self.x = None; self.now = None; self.last_vo = None; self.last_R = None
        self.omega = np.zeros(3); self.latest_imu = None; self.latest_vo = None
        self.imu_count = 0; self.vo_count = 0; self.rejected = 0
        self.rows = []; self.imu_stamps = []; self.imu_values = []
        self.path = PathMsg()
        self.pub = self.create_publisher(Odometry, '/eskf/odom', 10)
        self.path_pub = self.create_publisher(PathMsg, '/eskf/path', 10)
        self.create_subscription(Imu, '/imu/data_raw', self.on_imu, 4096)
        self.create_subscription(Odometry, '/vo/odom', self.on_vo, 100)
        self.create_timer(1., self.report)
        self.get_logger().info(f'ESKF-B ready; IMU correction {-self.offset/1e6:.3f} ms')

    def on_imu(self, msg):
        t = stamp_ns(msg)-self.offset
        a = msg.linear_acceleration
        value = np.array([a.x,a.y,a.z])
        if not np.isfinite(value).all() or (self.latest_imu is not None and t <= self.latest_imu):
            self.rejected += 1; self.get_logger().error('Invalid or nonmonotonic IMU'); return
        self.latest_imu = t; self.imu_count += 1
        self.imu_stamps.append(t+self.offset); self.imu_values.append(value)
        self.imu.append((t,value)); self.drain()

    def on_vo(self, msg):
        t = stamp_ns(msg)
        if self.latest_vo is not None and t <= self.latest_vo:
            self.rejected += 1; self.get_logger().error('Nonmonotonic VO'); return
        self.latest_vo = t; self.vo_count += 1
        self.vo.append(msg); self.drain()

    def step(self, end):
        dt = (end-self.now)*1e-9
        if dt <= 0: return
        age = (self.now-self.last_vo)*1e-9
        phi = self.omega*.1*np.exp(-age/.1)*(-np.expm1(-dt/.1))
        Q = process_covariance(self.x,self.held,phi,dt,self.Rsc,self.Sa,self.Sangle,self.Sb)
        self.x,F = propagate(self.x,self.held,phi,dt,self.Rsc,self.g)
        self.P = F@self.P@F.T+Q; self.P = (self.P+self.P.T)/2
        self.now = end

    def drain(self):
        while self.vo and self.latest_imu is not None:
            msg = self.vo[0]; t = stamp_ns(msg)
            if self.latest_imu < t: return
            self.vo.popleft()
            p = msg.pose.pose.position; q = msg.pose.pose.orientation
            p = np.array([p.x,p.y,p.z]); R = Rotation.from_quat([q.x,q.y,q.z,q.w])
            if self.x is None:
                while self.imu and self.imu[0][0] <= t:
                    _,self.held = self.imu.popleft()
                if self.held is None:
                    self.rejected += 1; self.get_logger().error('No IMU history at first VO; skipping pose'); continue
                self.x = State(p.copy(),np.zeros(3),R,self.b.copy())
                self.now = self.last_vo = t; self.last_R = R
                e = np.full(6,np.nan); nis = np.nan
            else:
                while self.imu and self.imu[0][0] <= t:
                    ti,a = self.imu.popleft(); self.step(ti); self.held = a
                self.step(t)
                self.x,self.P,e,nis = update(self.x,self.P,p,R,self.V)
                self.omega = (self.last_R.inv()*R).as_rotvec()/((t-self.last_vo)*1e-9)
                self.last_R = R; self.last_vo = t
            self.publish_state(msg,e,nis,p,R)

    def publish_state(self, source,e,nis,p,R):
        x = self.x; A = x.R.as_matrix(); q = x.R.as_quat()
        msg = Odometry(); msg.header = source.header; msg.child_frame_id = 'eskf_camera'
        msg.pose.pose.position.x,msg.pose.pose.position.y,msg.pose.pose.position.z = map(float,x.p)
        msg.pose.pose.orientation.x,msg.pose.pose.orientation.y,msg.pose.pose.orientation.z,msg.pose.pose.orientation.w = map(float,q)
        idx = [0,1,2,6,7,8]; J = np.eye(6); J[3:,3:] = A
        msg.pose.covariance = (J@self.P[np.ix_(idx,idx)]@J.T).ravel().tolist()
        v = A.T@x.v
        msg.twist.twist.linear.x,msg.twist.twist.linear.y,msg.twist.twist.linear.z = map(float,v)
        Jv = np.zeros((3,12)); Jv[:,3:6] = A.T; Jv[:,6:9] = skew(v)
        C = np.zeros((6,6)); C[:3,:3] = Jv@self.P@Jv.T; C[3:,3:] = 1e6*self.I
        msg.twist.covariance = C.ravel().tolist()
        self.pub.publish(msg)
        pose = PoseStamped(); pose.header = msg.header; pose.pose = msg.pose.pose
        self.path.header = msg.header; self.path.poses.append(pose); self.path_pub.publish(self.path)
        T = np.eye(4); T[:3,:3] = A; T[:3,3] = x.p
        raw = np.eye(4); raw[:3,:3] = R.as_matrix(); raw[:3,3] = p
        self.rows.append((self.now,T,np.r_[x.p,x.v,q,x.b],self.P.copy(),e,nis,raw))

    def report(self):
        self.get_logger().info(f'IMU={self.imu_count} VO={self.vo_count} fused={len(self.rows)} pending={len(self.vo)} buffered IMU={len(self.imu)} rejected={self.rejected}')

    def save(self):
        self.report()
        if not self.rows: return
        path = Path(self.get_parameter('output_file').value).expanduser(); path.parent.mkdir(parents=True,exist_ok=True)
        t,T,x,P,e,n,raw = zip(*self.rows)
        np.savez(path,timestamps_ns=np.array(t,dtype=np.int64),timestamps=np.array(t,dtype=np.int64)*1e-9,poses=T,states=x,covariances=P,innovations=e,nis=n,vo_poses=raw,imu_timestamps_ns=np.array(self.imu_stamps,dtype=np.int64),imu_acceleration=self.imu_values)
        print(f'Saved {len(t)} fused poses to {path}; pending VO={len(self.vo)}')


def main(args=None):
    rclpy.init(args=args); node = EskfNode()
    try: rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException): pass
    finally:
        node.save(); node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()

if __name__ == '__main__': main()

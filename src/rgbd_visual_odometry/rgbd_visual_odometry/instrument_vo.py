
from pathlib import Path
import ast
import re

ROOT = Path(__file__).resolve().parent

source = ROOT / "rgbd_vo_node_original.py"
target = ROOT / "rgbd_vo_node.py"

code = source.read_text()


def replace_once(old, new):
    global code

    if old.startswith("(?m)"):
        code, count = re.subn(old, lambda _: new, code)
        if count != 1:
            raise RuntimeError(f"Regex matches: {count}")
        return

    count = code.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match, found {count}:\n"
            f"{old}"
        )

    code = code.replace(old, new, 1)


# ==========================================
# 1. Import profiling tools
# ==========================================

replace_once(
    "import numpy as np",
    """import numpy as np
import time
from collections import defaultdict, Counter"""
)


# ==========================================
# 2. Initialize profiling storage
# ==========================================

replace_once(
    "self.frame_count = 0",
    """self.profile = defaultdict(list)

        self.rgb_received = []
        self.depth_received = []

        self.rgb_matched = []
        self.depth_matched = []

        self.profile_start = time.perf_counter()

        self.frame_count = 0"""
)


# ==========================================
# 3. Count subscriber arrivals
# ==========================================

replace_once(
    "# Synchronize RGB and depth timestamps",
    """self.rgb_sub.registerCallback(self.count_rgb)
        self.depth_sub.registerCallback(self.count_depth)

        # Synchronize RGB and depth timestamps"""
)


# ==========================================
# 4. Instrument synchronized callback
# ==========================================

replace_once(
    "self.sync.registerCallback(self.rgbd_callback)",
    "self.sync.registerCallback(self.profiled_callback)"
)


# ==========================================
# 5. Add profiling methods
# ==========================================

replace_once(
    "    def save_results(self):",
    """    @staticmethod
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

        print('\\\\n========== VO PERFORMANCE ==========')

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

        print('\\\\n========== TIMING (ms) ==========')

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

            print('\\\\n========== SYNCHRONIZATION ==========')
            print('Mean RGB-depth offset (ms):', np.mean(dt))
            print('Max RGB-depth offset (ms):', np.max(dt))

        elapsed = time.perf_counter() - self.profile_start

        print('\\\\nNode lifetime (s):', elapsed)

        output = (
            FilePath.home()
            / 'ros2_ws'
            / 'vo_profiling'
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

    def save_results(self):"""
)


# ==========================================
# 6. CvBridge conversion
# ==========================================

replace_once(
    "        color = self.bridge.imgmsg_to_cv2(",
    """        start = time.perf_counter_ns()

        color = self.bridge.imgmsg_to_cv2("""
)

replace_once(
    "        color_o3d = o3d.geometry.Image(",
    """        self.profile['cv_bridge'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        start = time.perf_counter_ns()

        color_o3d = o3d.geometry.Image("""
)


# ==========================================
# 7. Open3D image construction
# ==========================================

replace_once(
    "        return o3d.geometry.RGBDImage.create_from_color_and_depth(",
    """        self.profile['o3d_image_construction'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        start = time.perf_counter_ns()

        result = o3d.geometry.RGBDImage.create_from_color_and_depth("""
)

replace_once(
    "    def rgbd_callback(self, rgb_msg, depth_msg):",
    """        self.profile['rgbd_construction'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        return result

    def rgbd_callback(self, rgb_msg, depth_msg):"""
)


# ==========================================
# 8. Open3D odometry computation
# ==========================================

replace_once(
    "        success, trans, info = (",
    """        start = time.perf_counter_ns()

        success, trans, info = ("""
)

replace_once(
    "        self.relative_transformations.append(trans.copy())",
    """        self.profile['open3d_odometry'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        self.relative_transformations.append(trans.copy())"""
)


# ==========================================
# 9. Pose accumulation
# ==========================================

replace_once(
    "        if success:",
    """        start = time.perf_counter_ns()

        if success:"""
)

replace_once(
    r"(?m)^        self\.previous_rgbd = current_rgbd[ \t]*\n(?:[ \t]*\n)*        self\.publish_pose",
    """        self.profile['pose_accumulation'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )

        self.previous_rgbd = current_rgbd
        self.publish_pose"""
)


# ==========================================
# 10. Odometry publication
# ==========================================

replace_once(
    "        self.odom_pub.publish(odom)",
    """        start = time.perf_counter_ns()

        self.odom_pub.publish(odom)

        self.profile['odom_publish'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )"""
)


# ==========================================
# 11. Path publication
# ==========================================

replace_once(
    "        self.path_pub.publish(self.path)",
    """        start = time.perf_counter_ns()

        self.path_pub.publish(self.path)

        self.profile['path_publish'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )"""
)


# ==========================================
# 12. TF publication
# ==========================================

replace_once(
    "        self.tf_broadcaster.sendTransform(tf)",
    """        start = time.perf_counter_ns()

        self.tf_broadcaster.sendTransform(tf)

        self.profile['tf_publish'].append(
            (time.perf_counter_ns() - start) * 1e-6
        )"""
)


# ==========================================
# 13. Print profiling report at shutdown
# ==========================================

replace_once(
    "        node.save_results()",
    """        node.profile_report()
        node.save_results()"""
)


# ==========================================
# 14. Validate syntax before overwriting
# ==========================================

ast.parse(code)

target.write_text(code)

print("Instrumentation installed:", target)
print("Original implementation preserved:", source)
print("Python syntax validation: PASSED")
print("Odometry algorithm unchanged")


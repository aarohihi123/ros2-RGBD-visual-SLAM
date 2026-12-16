from pathlib import Path
import re
import ast
import hashlib

ROOT = Path(__file__).resolve().parent

PACKAGE = ROOT / "rgbd_visual_odometry"

SOURCE = PACKAGE / "rgbd_vo_node.py"

TARGET = PACKAGE / "rgbd_vo_optimized_node.py"

original = SOURCE.read_text()
s = original

def replace_once(old, new):

    global s

    count = s.count(old)

    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match, found {count}: "
            f"{old!r}"
        )

    s = s.replace(old, new, 1)


def replace_regex(pattern, replacement):

    global s

    updated, count = re.subn(
        pattern,
        replacement,
        s
    )

    if count != 1:
        raise RuntimeError(
            f"Expected exactly one regex match, "
            f"found {count}: {pattern}"
        )

    s = updated


# 1. OpenCV dependency

replace_once(
    "import open3d as o3d",
    "import open3d as o3d\nimport cv2"
)


# 2. Separate class and ROS2 node name

replace_once(
    "class RGBDVisualOdometry(Node):",
    "class RGBDVisualOdometryOptimized(Node):"
)

replace_once(
    "super().__init__('rgbd_vo_node')",
    "super().__init__('rgbd_vo_optimized_node')"
)

replace_once(
    "node = RGBDVisualOdometry()",
    "node = RGBDVisualOdometryOptimized()"
)


# 3. Resolution and scaled intrinsics

replace_regex(
    r"self\.K = o3d\.camera\.PinholeCameraIntrinsic"
    r"\([^)]*\)",
    """self.width = 320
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
        )"""
)


# 4. Optimized pyramid iteration schedule

replace_once(
    "self.option = o3d.pipelines.odometry.OdometryOption()",
    """self.option = o3d.pipelines.odometry.OdometryOption()

        self.option.iteration_number_per_pyramid_level = (
            o3d.utility.IntVector([5, 3, 1])
        )"""
)


# 5. Previous-motion initialization

replace_once(
    "self.previous_rgbd = None",
    """self.previous_rgbd = None
        self.previous_motion = np.eye(4)

        self.information_matrices = []
        self.initial_transformations = []"""
)


# 6. Resize RGB and depth before Open3D conversion

replace_once(
    "        color_o3d = o3d.geometry.Image(",
    """        if color.shape[:2] != (480, 640):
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

        color_o3d = o3d.geometry.Image("""
)


# 7. Pass previous relative motion to Open3D

replace_regex(
    r"(self\.K,\s*)np\.eye\(4\),",
    r"\1self.previous_motion.copy(),"
)


# 8. Save registration diagnostics

replace_once(
    "self.relative_transformations.append(trans.copy())",
    """self.initial_transformations.append(
            self.previous_motion.copy()
        )

        self.information_matrices.append(
            info.copy()
        )

        self.relative_transformations.append(trans.copy())"""
)


# 9. Update motion initialization after success

replace_once(
    "self.success_count += 1",
    """self.success_count += 1
            self.previous_motion = trans.copy()"""
)


# 10. Reset motion initialization after failure

replace_once(
    "self.failure_count += 1",
    """self.failure_count += 1
            self.previous_motion = np.eye(4)"""
)


# 11. Separate output directories

replace_once(
    "/ 'vo_results'",
    "/ 'vo_results_optimized'"
)

replace_once(
    "/ 'vo_profiling'",
    "/ 'vo_profiling_optimized'"
)


# 12. Save additional diagnostics

replace_once(
    "        print('Results saved to:', folder)",
    """        np.save(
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

        print('Results saved to:', folder)"""
)


# 13. Startup identification

replace_once(
    "'RGB-D visual odometry node ready'",
    "'Optimized RGB-D VO ready: "
    "320x240, [5,3,1], previous motion'"
)


# Validate syntax before writing anything.

ast.parse(s)
compile(s, str(TARGET), "exec")

if TARGET.exists():

    if TARGET.read_text() != s:
        raise RuntimeError(
            f"{TARGET} already exists with different content. "
            "Refusing to overwrite."
        )

TARGET.write_text(s)

assert SOURCE.read_text() == original

print("\n========== GENERATION REPORT ==========")

print("Original:", SOURCE)
print("Optimized:", TARGET)
print("Syntax validation: PASSED")
print("Original source unchanged: YES")

print(
    "Original SHA256:",
    hashlib.sha256(original.encode()).hexdigest()
)

print(
    "Optimized SHA256:",
    hashlib.sha256(s.encode()).hexdigest()
)

print("Resolution: 320x240")
print("Iterations: [5, 3, 1]")
print("Initialization: previous motion")
print("Ground truth used: NO")

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path.home() / "ros2_ws/vo_results/evaluation"

offline = np.load(folder / "offline_evaluation.npz")
ros = np.load(folder / "ros2_evaluation.npz")

gt = ros["groundtruth"][:, :3, 3]
off = offline["aligned"][:, :3, 3]
est = ros["aligned"][:, :3, 3]

t = ros["timestamps"] - ros["timestamps"][0]

# ==========================================
# 1. 3D trajectory comparison
# ==========================================

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

ax.plot(*gt.T, color="black", label="Ground truth",
        linewidth=2)

ax.plot(*off.T, color="blue", label="Offline VO",
        linestyle="--")

ax.plot(*est.T, color="red", label="ROS2 VO",
        linestyle=":")

ax.scatter(*gt[0], color="green", s=60, label="Start")
ax.scatter(*gt[-1], color="orange", s=60, label="End")

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_zlabel("Z (m)")
ax.set_title("3D Trajectory Comparison")
ax.set_box_aspect(np.ptp(gt, axis=0))
ax.legend()

plt.tight_layout()
plt.savefig(folder / "trajectory_3d.png", dpi=200)

# ==========================================
# 2. Position components
# ==========================================

fig, axes = plt.subplots(3, 1, figsize=(12, 9),
                         sharex=True)

for i, axis in enumerate(["X", "Y", "Z"]):

    axes[i].plot(t, gt[:, i], "k",
                 label="Ground truth")

    axes[i].plot(t, off[:, i], "b--",
                 label="Offline VO")

    axes[i].plot(t, est[:, i], "r:",
                 label="ROS2 VO")

    axes[i].set_ylabel(f"{axis} (m)")
    axes[i].grid(alpha=0.3)
    axes[i].legend()

axes[-1].set_xlabel("Time (s)")
fig.suptitle("Position Comparison")

plt.tight_layout()
plt.savefig(folder / "position_comparison.png", dpi=200)

# ==========================================
# 3. Absolute trajectory error
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(t, offline["ate"] * 1000,
         "b--", label="Offline VO")

plt.plot(t, ros["ate"] * 1000,
         "r", label="ROS2 VO", alpha=0.8)

plt.xlabel("Time (s)")
plt.ylabel("Position error (mm)")
plt.title("Absolute Trajectory Error")
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig(folder / "ate_comparison.png", dpi=200)

# ==========================================
# 4. Relative translation error
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(t[1:], offline["rpe_translation"] * 1000,
         "b--", label="Offline VO")

plt.plot(t[1:], ros["rpe_translation"] * 1000,
         "r", label="ROS2 VO", alpha=0.8)

plt.xlabel("Time (s)")
plt.ylabel("Relative translation error (mm)")
plt.title("Relative Pose Error - Translation")
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig(folder / "rpe_translation.png", dpi=200)

# ==========================================
# 5. Relative rotation error
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(t[1:], offline["rpe_rotation"],
         "b--", label="Offline VO")

plt.plot(t[1:], ros["rpe_rotation"],
         "r", label="ROS2 VO", alpha=0.8)

plt.xlabel("Time (s)")
plt.ylabel("Relative rotation error (degrees)")
plt.title("Relative Pose Error - Rotation")
plt.grid(alpha=0.3)
plt.legend()

plt.tight_layout()
plt.savefig(folder / "rpe_rotation.png", dpi=200)

print("All five plots saved to:", folder)

plt.show()

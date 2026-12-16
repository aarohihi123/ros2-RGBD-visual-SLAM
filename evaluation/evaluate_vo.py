import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

dataset = Path.home() / "Downloads/rgbd_dataset_freiburg1_xyz/files"
results = Path.home() / "ros2_ws/vo_results"

gt = np.loadtxt(dataset / "groundtruth.txt")
gt = gt[np.argsort(gt[:, 0])]

gt_t = gt[:, 0]

# Convert ground truth into 4x4 transformation matrices
gt_poses = np.repeat(np.eye(4)[None], len(gt), axis=0)

gt_poses[:, :3, 3] = gt[:, 1:4]

gt_poses[:, :3, :3] = Rotation.from_quat(
    gt[:, 4:8]
).as_matrix()


def associate(timestamps, poses):

    est_indices = []
    gt_indices = []

    for i, t in enumerate(timestamps):

        j = np.argmin(np.abs(gt_t - t))

        if abs(gt_t[j] - t) <= 0.02:
            est_indices.append(i)
            gt_indices.append(j)

    return (
        timestamps[est_indices],
        poses[est_indices],
        gt_poses[gt_indices]
    )


def align_se3(estimated, reference):

    X = estimated[:, :3, 3]
    Y = reference[:, :3, 3]

    mean_X = X.mean(axis=0)
    mean_Y = Y.mean(axis=0)

    X_centered = X - mean_X
    Y_centered = Y - mean_Y

    H = X_centered.T @ Y_centered

    U, S, Vt = np.linalg.svd(H)

    D = np.eye(3)

    if np.linalg.det(Vt.T @ U.T) < 0:
        D[2, 2] = -1

    R = Vt.T @ D @ U.T
    t = mean_Y - R @ mean_X

    alignment = np.eye(4)
    alignment[:3, :3] = R
    alignment[:3, 3] = t

    aligned = alignment @ estimated

    return aligned, alignment


def calculate_ate(estimated, reference):

    error = np.linalg.norm(
        estimated[:, :3, 3] - reference[:, :3, 3],
        axis=1
    )

    return error


def calculate_rpe(estimated, reference, delta=1):

    est_relative = (
        np.linalg.inv(estimated[:-delta])
        @ estimated[delta:]
    )

    gt_relative = (
        np.linalg.inv(reference[:-delta])
        @ reference[delta:]
    )

    error = np.linalg.inv(gt_relative) @ est_relative

    translation_error = np.linalg.norm(
        error[:, :3, 3],
        axis=1
    )

    rotation_error = np.degrees(
        Rotation.from_matrix(
            error[:, :3, :3]
        ).magnitude()
    )

    return translation_error, rotation_error


def rmse(error):

    return np.sqrt(np.mean(error**2))


def evaluate(name, folder):

    timestamps = np.load(folder / "rgb_timestamps.npy")
    poses = np.load(folder / "estimated_poses.npy")

    timestamps, estimated, reference = associate(
        timestamps, poses
    )

    aligned, alignment = align_se3(
        estimated, reference
    )

    ate = calculate_ate(aligned, reference)

    rpe_t, rpe_r = calculate_rpe(
        aligned, reference, delta=1
    )

    print(f"\n========== {name} ==========")

    print("Matched poses:", len(estimated))

    print("\n--- ATE ---")
    print("RMSE (m):", rmse(ate))
    print("Mean (m):", ate.mean())
    print("Median (m):", np.median(ate))
    print("Maximum (m):", ate.max())

    print("\n--- RPE: Translation ---")
    print("RMSE (m):", rmse(rpe_t))
    print("Mean (m):", rpe_t.mean())
    print("Maximum (m):", rpe_t.max())

    print("\n--- RPE: Rotation ---")
    print("RMSE (deg):", rmse(rpe_r))
    print("Mean (deg):", rpe_r.mean())
    print("Maximum (deg):", rpe_r.max())

    output = results / "evaluation"
    output.mkdir(parents=True, exist_ok=True)

    np.savez(
        output / f"{name.lower()}_evaluation.npz",
        timestamps=timestamps,
        estimated=estimated,
        aligned=aligned,
        groundtruth=reference,
        alignment=alignment,
        ate=ate,
        rpe_translation=rpe_t,
        rpe_rotation=rpe_r
    )


if __name__ == "__main__":

    evaluate("OFFLINE", dataset)
    evaluate("ROS2", results)


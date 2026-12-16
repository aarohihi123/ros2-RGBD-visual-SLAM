# ros2-RGBD-visual-SLAM

3D reconstruction and trajectory estimation from an RGB-D camera and accelerometer readings, built around ROS 2 and the TUM RGB-D dataset.

> **Status: work in progress.** Visual odometry (VO) and a VO-only EKF are working. Accelerometer fusion is being investigated, and its results are not final.

## Overview

The project estimates a camera trajectory from RGB-D frames and tests whether adding accelerometer measurements improves it.

| Model | Description | ATE RMSE |
|---|---|---|
| M1 | Raw visual odometry | TODO |
| M2 | EKF with VO and a constant-velocity motion model | 2.834 cm (full sequence; to be recomputed on the held-out interval for a fair comparison) |
| M3 | EKF with VO and an uncalibrated accelerometer | pending |
| M4 | EKF with VO and a calibrated accelerometer (online bias) | pending |

All four models will be compared on the same held-out evaluation interval. M4 is not assumed to beat M2: without a gyroscope, gravity compensation depends on VO orientation, which may degrade the estimate. Showing why would be a valid result too.

## Design principles

- **Ground truth is for evaluation only.** No ground-truth poses are used in calibration or in the runtime filter.
- **Calibration and evaluation data are kept separate** to avoid leakage.
- **No gyroscope.** The dataset has none, so orientation comes from VO and is held or propagated between frames.

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | Source code (TODO: list the scripts and what each does) |
| `rgbd_associations/` | Associated RGB, depth and timestamp pairs |
| `vo_results/` | Visual odometry output |
| `vo_results_optimized/` | Output of the optimized VO |
| `vo_results_verified/` | Verified VO output |
| `optimized_runs/run_A_015/` | An optimized run and its results |
| `ekf_vo_results/` | Output of the VO + constant-velocity EKF |
| `evaluation/` | Trajectory evaluation (ATE) |

## Requirements

- macOS on Apple Silicon (developed on an M4 MacBook Air)
- ROS 2 Jazzy through [RoboStack](https://robostack.github.io/GettingStarted)
- Python with `numpy`, `scipy` and `open3d`
- [TUM RGB-D dataset](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (TODO: state which sequence, e.g. `rgbd_dataset_freiburg1_xyz`)

## Setup

```bash
conda create -n ros_env --override-channels -c conda-forge -c robostack-jazzy ros-jazzy-desktop
conda activate ros_env
brew install libusb          # needed by Open3D on macOS
python -m pip install open3d
```

## Usage

TODO: add the commands you actually run, in order. For example:

```bash
conda activate ros_env
python src/<visual_odometry_script>.py <path/to/rgbd_dataset_folder>
python src/<ekf_script>.py
python evaluation/<evaluate_script>.py
```

## Method

1. **Visual odometry:** RGB-D frames are associated by timestamp and camera motion is estimated frame to frame.
2. **VO-only EKF:** a constant-velocity filter smooths the trajectory, with process noise absorbing unmodelled acceleration.
3. **Accelerometer fusion (in progress):**
   - Nominal state: position, velocity, orientation and accelerometer bias, implemented as an error-state Kalman filter.
   - Bias is estimated online and checked against an offline least-squares estimate, using VO only.
   - Orientation is held or damped between VO frames, and orientation uncertainty is propagated into the acceleration prediction.
   - Candidate orientation models for visual dropouts: hold, constant angular velocity, exponentially damped, and time-limited extrapolation.

## Results

TODO: add trajectory plots, the ATE table and a point cloud screenshot (put images in a `docs/` folder and link them here).

## Known limitations

- Without a gyroscope, gravity compensation relies on VO orientation, and a small tilt error leaks into the acceleration estimate.
- Constant angular velocity extrapolation degrades predictions beyond about 300 ms, so it should not be unbounded.
- Accelerometer samples are irregular and contain repeated readings, so original timestamps are kept for integration.

## Acknowledgements

TUM RGB-D dataset: Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012.

## License

TODO: add a license.

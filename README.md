# RGB-D Visual Odometry, Error-State Kalman Filtering and 3D Reconstruction in ROS2

A ROS2-based RGB-D perception, state estimation and dense 3D reconstruction pipeline implemented and evaluated using the TUM RGB-D benchmark dataset.

The project investigates the integration of visual odometry and accelerometer measurements through an Error-State Kalman Filter (ESKF), followed by volumetric reconstruction using Truncated Signed Distance Function (TSDF) integration.

## Project Objectives

- Implement an RGB-D visual odometry pipeline.
- Estimate camera motion using visual and inertial measurements.
- Investigate accelerometer fusion in the absence of gyroscope measurements.
- Construct a dense 3D representation of the environment using TSDF integration.
- Evaluate trajectory accuracy and estimator consistency.
- Identify limitations associated with visual-inertial information dependence.

## System Architecture

```text
TUM RGB-D Dataset
        |
        v
ROS2 Dataset Publisher
        |
        +-----------------------+
        |                       |
   RGB-D Frames          Accelerometer
        |                       |
        v                       |
Visual Odometry                 |
        |                       |
        +-----------+-----------+
                    |
                    v
          Error-State Kalman Filter
                    |
                    v
             Estimated Poses
                    |
          RGB-D Frames + Poses
                    |
                    v
             TSDF Integration
                    |
                    v
          Dense 3D Reconstruction
```

## ROS2 Packages

| Package | Description |
|---|---|
| `tum_dataset_publisher` | Publishes timestamped RGB, depth, camera information and accelerometer measurements. |
| `rgbd_visual_odometry` | Estimates relative camera motion and constructs a visual odometry trajectory. |
| `state_estimation` | Implements error-state Kalman filtering using visual odometry and accelerometer measurements. |
| `rgbd_mapping` | Integrates RGB-D observations and estimated camera poses into a TSDF volume and extracts a 3D mesh. |

## Dataset

Experiments are conducted using the `rgbd_dataset_freiburg1_xyz` sequence from the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset).

| Parameter | Value |
|---|---:|
| RGB frames | 797 |
| Depth frames | 797 |
| Accelerometer samples | 15,158 |
| Evaluated poses | 797 |
| Gyroscope measurements | Unavailable |

Ground-truth trajectories are used for trajectory evaluation, rather than as runtime filter measurements.

## Methodology

### 1. RGB-D Visual Odometry

Camera motion is estimated between successive RGB-D observations. Relative transformations are accumulated to obtain a camera trajectory.

### 2. Error-State Kalman Filter

The nominal state consists of:

- Position
- Velocity
- Orientation
- Accelerometer bias

The filter maintains a 12-dimensional error-state covariance.

Accelerometer measurements are used for translational state propagation, while visual odometry provides pose information for correction and supports attitude propagation.

Since gyroscope measurements are unavailable, orientation estimation depends on visual information. This introduces limitations in gravity compensation and statistical independence.

### 3. Accelerometer Calibration

Accelerometer measurements are investigated using offline bias and temporal calibration, followed by online bias estimation.

The original accelerometer timestamps are retained to account for nonuniform sampling intervals and repeated measurements.

### 4. TSDF Mapping

RGB-D observations are integrated into a volumetric TSDF representation using estimated camera poses.

A triangular surface mesh is extracted from the resulting volume for visualization and geometric analysis.

## Experimental Results

### Trajectory Estimation

Visual odometry and ESKF trajectories are evaluated against interpolated ground-truth poses using first-pose alignment.

| Metric | Visual Odometry | ESKF |
|---|---:|---:|
| Absolute position RMSE | 94.593 mm | 94.385 mm |
| Absolute orientation RMSE | 3.729° | 3.737° |
| Relative translation RMSE | 5.629 mm | 2.632 mm |
| Relative rotation RMSE | 0.425° | 0.444° |

Relative errors are evaluated between consecutive poses.

The ESKF reduces relative translational RMSE by approximately **53.25%**, indicating improved short-term translational accuracy.

However, absolute trajectory accuracy remains approximately unchanged, while rotational error increases slightly. Accelerometer fusion therefore does not demonstrate a substantial improvement in global trajectory accuracy on this sequence.

### Estimated Trajectories

![Estimated trajectories](github_plots/trajectory_3d.png)

### Trajectory Error Analysis

![Trajectory errors](github_plots/trajectory_errors.png)

### Statistical Consistency

Estimator consistency is investigated using Normalized Innovation Squared (NIS) and Normalized Estimation Error Squared (NEES).

| Metric | Observed Mean | Theoretical Expected Mean |
|---|---:|---:|
| NIS | 0.1055 | 6 |
| Position NEES | 33.299 | 3 |
| Orientation NEES | 17.351 | 3 |
| Joint pose NEES | 50.597 | 6 |

#### Normalized Innovation Squared

![NIS analysis](github_plots/nis.png)

All 796 valid NIS measurements fall below the nominal 95% chi-square interval.

#### Normalized Estimation Error Squared

![NEES analysis](github_plots/nees_timeseries.png)

The observed NEES values substantially exceed their theoretical expectations, suggesting that the estimated covariance does not adequately represent the actual trajectory error.

The NEES results remain subject to verification of the attitude-error convention used in the evaluation.

### Discussion

The combination of low NIS and high NEES indicates a mismatch between the filter's statistical assumptions and its observed behaviour.

A potential contributing factor is the reuse of visual odometry information during both attitude propagation and measurement correction. Without a gyroscope, the prediction and measurement processes cannot be assumed to be fully independent.

The experimental results demonstrate the limitations of the current estimator configuration rather than establishing a statistically consistent visual-inertial estimation system.

The precise contribution of prediction-measurement correlation has not been isolated experimentally.

## Dense 3D Reconstruction

TSDF integration produces a dense triangular mesh of the observed environment.

| Mapping Parameter | Value |
|---|---:|
| Voxel size | 0.02 m |
| Truncation distance | 0.06 m |
| Integrated frames | 797 |
| Mesh vertices | 52,606 |
| Mesh triangles | 94,381 |
| Approximate surface area | 11.9 m² |
| Watertight mesh | No |

The reconstruction can be visualized using Open3D and ROS2 RViz.

## Additional Experimental Analysis

Additional diagnostic plots are available in the `github_plots/` directory.

| Diagnostic | Plot |
|---|---|
| Trajectory projections | [View](github_plots/trajectory_projections.png) |
| VO–ESKF trajectory differences | [View](github_plots/vo_eskf_difference.png) |
| Covariance error envelopes | [View](github_plots/covariance_error_envelopes.png) |
| Innovation autocorrelation | [View](github_plots/innovation_autocorrelation.png) |
| Covariance eigenvalues | [View](github_plots/covariance_eigenvalues.png) |
| Accelerometer measurements | [View](github_plots/accelerometer.png) |

## Development Environment

- Apple Silicon M4 MacBook Air
- macOS
- ROS2 Jazzy via RoboStack
- Python
- NumPy
- SciPy
- OpenCV
- Open3D
- RViz2

## Known Limitations

- Gyroscope measurements are unavailable.
- Gravity compensation depends on visual orientation estimates.
- Visual information is reused in attitude propagation and measurement correction.
- Accelerometer measurements exhibit nonuniform sampling and repeated readings.
- Statistical consistency remains unresolved.
- No explicit loop closure or global pose-graph optimization is implemented.
- TSDF reconstruction depends on the accuracy of the estimated trajectory.
- Results are currently limited to a single benchmark sequence.

## Future Work

- Incorporate gyroscope measurements using a suitable visual-inertial dataset.
- Investigate statistically consistent visual-inertial estimation.
- Explore alternative visual-inertial fusion architectures.
- Incorporate loop closure and global trajectory optimization.
- Evaluate the pipeline across multiple datasets and motion conditions.

## Acknowledgements

TUM RGB-D Benchmark:

Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2012.

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    TimerAction,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    return LaunchDescription([

        SetEnvironmentVariable('OMP_NUM_THREADS', '1'),
        SetEnvironmentVariable('OPENBLAS_NUM_THREADS', '1'),

        DeclareLaunchArgument(
            'rviz', default_value='true'
        ),

        DeclareLaunchArgument(
            'play_dataset', default_value='true'
        ),

        # Optimized visual odometry
        Node(
            package='rgbd_visual_odometry',
            executable='rgbd_vo_optimized',
            output='screen',
        ),

        # Error-state Kalman filter
        Node(
            package='state_estimation',
            executable='eskf',
            output='screen',
        ),

        # TSDF mapping
        Node(
            package='rgbd_mapping',
            executable='tsdf_mapper',
            name='tsdf_mapping',
            output='screen',
            parameters=[{
                'voxel_size': 0.02,
                'sdf_trunc': 0.06,
                'frame_stride': 1,
                'volume_length': 5.0,
                'origin_x': -3.0,
                'origin_y': -2.5,
                'origin_z': -0.5,
            }],
        ),

        # Static world-to-odom transform
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=[
                '--x', '0',
                '--y', '0',
                '--z', '0',
                '--roll', '0',
                '--pitch', '0',
                '--yaw', '0',
                '--frame-id', 'world',
                '--child-frame-id', 'odom',
            ],
            output='screen',
        ),

        # Optional RViz visualization
        Node(
            package='rviz2',
            executable='rviz2',
            output='screen',
            condition=IfCondition(
                LaunchConfiguration('rviz')
            ),
        ),

        # Delayed dataset playback
        TimerAction(
            period=8.0,
            actions=[
                Node(
                    package='tum_dataset_publisher',
                    executable='tum_player',
                    output='screen',
                    condition=IfCondition(
                        LaunchConfiguration('play_dataset')
                    ),
                ),
            ],
        ),

    ])

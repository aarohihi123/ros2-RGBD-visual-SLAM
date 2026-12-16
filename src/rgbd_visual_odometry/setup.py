from setuptools import find_packages, setup

package_name = 'rgbd_visual_odometry'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='aarohi',
    maintainer_email='aarohihihi@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'rgbd_vo = rgbd_visual_odometry.rgbd_vo_node:main',
            'rgbd_vo_optimized = rgbd_visual_odometry.rgbd_vo_optimized_node:main',
        ],
    },
)

from setuptools import find_packages, setup

package_name = 'robx7_control'

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    tests_require=['pytest'],
    zip_safe=True,
    maintainer='arch',
    maintainer_email='andres.gonzalez5767@alumnos.udg.mx',
    description='Control y cinematica del manipulador robx7.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'sorter_node = robx7_control.sorter_node:main',
            'rviz_markers = robx7_control.rviz_markers:main',
            'collision_check = robx7_control.collision_check:main',
        ],
    },
)
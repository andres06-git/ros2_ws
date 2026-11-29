from setuptools import setup

package_name = 'robx7_vision'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='arch',
    maintainer_email='arch@example.com',
    description='Deteccion de objetos por color para el robot robx7',
    license='TODO',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'color_detector = robx7_vision.color_detector:main',
        ],
    },
)
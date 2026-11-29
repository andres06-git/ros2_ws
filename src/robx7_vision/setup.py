import glob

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
        # Modelo de la red (model.npz); si no existe, el detector usa HSV.
        ('share/' + package_name + '/model', glob.glob('model/*.npz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='arch',
    maintainer_email='andres.gonzalez5767@alumnos.udg.mx',
    description='Deteccion de objetos por color para el robot robx7',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'color_detector = robx7_vision.color_detector:main',
            'dataset_generator = robx7_vision.dataset_generator:main',
            'train_classifier = robx7_vision.train_classifier:main',
            'generate_world = robx7_vision.scene_logic:main_generate_world',
        ],
    },
)
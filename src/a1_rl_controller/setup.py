import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'a1_rl_controller'

def generate_data_files(source_dir, install_base):
    data_files = []
    for root, _, files in os.walk(source_dir):
        if files:
            dest = os.path.join(install_base, os.path.relpath(root, source_dir))
            source_files = [os.path.join(root, f) for f in files]
            data_files.append((dest, source_files))
    return data_files

data_files = [
    ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
    ('share/' + package_name, ['package.xml']),
    (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
]
# Model ve mesh dizinlerini özyinelemeli ekle
data_files.extend(generate_data_files('models', os.path.join('share', package_name, 'models')))

setup(
    name=package_name,
    version='0.0.1',
    packages=find_packages(exclude=['test']),
    data_files=data_files,
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Halit',
    maintainer_email='your_email@example.com',
    description='A1 Quadruped RL Controller',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'rl_policy_stand = a1_rl_controller.rl_policy_stand:main',
            'rl_policy_walk = a1_rl_controller.rl_policy_walk:main',
            'rl_policy_omni = a1_rl_controller.rl_policy_omni:main',
            'omni_ui_node = a1_rl_controller.omni_ui_node:main',
            'a1_eval = a1_rl_controller.eval_node:main',
            'a1_eval_report = a1_rl_controller.eval_metrics:main',
        ],
    },
)
from glob import glob

from setuptools import find_packages, setup

import re
from pathlib import Path

#gets all the eligible runs, (detect, detect2, detect3 ...)
def detection_weight_files(model_dir: str) -> list:
    data_files = []

    for run_dir in sorted(Path(model_dir, "runs").glob("detect*")):
        if not re.fullmatch(r"detect[0-9]*", run_dir.name):
            continue

        weights_dir = run_dir / "train" / "weights"
        checkpoint = weights_dir / "best.pt"
        if not checkpoint.is_file():
            continue

        files = [str(checkpoint)]
        engine = weights_dir / "best.engine"
        if engine.is_file():
            files.append(str(engine))

        destination = f"share/{package_name}/{weights_dir.as_posix()}"
        data_files.append((destination, files))

    return data_files


package_name = 'computer_vision'

setup(
    name=package_name,
    version='0.0.0',
    packages=[
        package_name,
        f'{package_name}.detection_manager',
        f'{package_name}.detector_modules',
    ],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (f'share/{package_name}/launch', glob('launch/*launch.py')),
        (
            f'share/{package_name}/detector_modules/models',
            glob('computer_vision/detector_modules/models/*'),
        ),
        *detection_weight_files("hazmat_detection"),
        *detection_weight_files("object_detection")
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Team ISAAC',
    maintainer_email='team.isaac@polito.it',
    description='computer vision package for ReseQ robot',
    license='GNU GPL v3.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'detector = computer_vision.detector:main',
            'computer_vision.detection_manager = computer_vision.detection_manager.detection_manager_node:main',
        ],
    },
)

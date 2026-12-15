#!/usr/bin/env python3
"""Export YOLO .pt models to TensorRT .engine (FP16) for NVIDIA Jetson.

Run this script **once** inside the Docker container on the Jetson device
to pre-generate TensorRT engine files.  Subsequent launches of the detector
node will pick up the cached .engine files and skip the export step.

Usage (inside the container):
    source /ros_entrypoint.sh
    python3 /ros2_ws/src/computer_vision/scripts/export_engines.py

The export takes ~2-5 minutes per model on an Orin Nano (FP16).
"""

import os
import sys
import time
import re
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from ultralytics import YOLO

#share_folder should be the models folder (hazmat_detection or object_detection)
def _latest_checkpoint(share_folder: str) -> Path:
    runs_dir = Path(share_folder) / "runs"
    candidates = []

    for run_dir in runs_dir.glob("detect*"):
        match = re.fullmatch(r"detect([0-9]*)", run_dir.name)
        checkpoint = run_dir / "train" / "weights" / "best.pt"
        if match and checkpoint.is_file():
            run_number = int(match.group(1) or "0")
            candidates.append((run_number, checkpoint))

    if not candidates:
        raise FileNotFoundError(f"No best.pt checkpoint found under {runs_dir}")

    return max(candidates, key=lambda candidate: candidate[0])[1]


def export_model(pt_path: str, name: str, half: bool = True) -> None:
    engine_path = pt_path.replace('.pt', '.engine')

    if os.path.isfile(engine_path):
        print(f'[{name}] Engine already exists: {engine_path} \u2014 skipping')
        return

    if not os.path.isfile(pt_path):
        print(f'[{name}] WARNING: weights not found at {pt_path} \u2014 skipping')
        return

    print(f'[{name}] Exporting {pt_path} \u2192 TensorRT (half={half}) \u2026')
    t0 = time.time()
    model = YOLO(pt_path)
    export_path = model.export(format='engine', half=half)
    elapsed = time.time() - t0
    print(f'[{name}] Done in {elapsed:.1f}s \u2192 {export_path}')


def main() -> None:
    try:
        share = get_package_share_directory('computer_vision')
    except Exception:
        print(
            'ERROR: computer_vision package not found. Make sure you sourced the workspace first.',
            file=sys.stderr,
        )
        sys.exit(1)

    models = [
        (f'{str(_latest_checkpoint(f"{share}/hazmat_detection"))}', 'hazmat'),
        (f'{str(_latest_checkpoint(f"{share}/object_detection"))}', 'object'),
    ]

    for pt_path, name in models:
        export_model(pt_path, name)

    print('\nAll exports complete.')


if __name__ == '__main__':
    main()

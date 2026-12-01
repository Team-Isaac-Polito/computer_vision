"""Evaluate a YOLO detection checkpoint on the complete hazmat test set.

Example, from the repository root:
    python hazmat_detection/evaluate.py --weights hazmat_detection/runs/detect2/train/weights/best.pt

Uses the existing training environment; never trains or downloads a model.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


HAZMAT_DIR = Path(__file__).resolve().parent


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True,
                        help="Checkpoint to evaluate (relative to the current directory or absolute).")
    parser.add_argument("--data", type=Path, default=HAZMAT_DIR / "dataset/data.yaml",
                        help="Dataset YAML; defaults to the dataset beside this script.")
    parser.add_argument("--output", type=Path,
                        help="Output parent directory; defaults to the checkpoint's experiment folder.")
    parser.add_argument("--device", default=None, help="Override automatic selection: mps, cpu, or 0 for CUDA.")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    if args.batch < 1 or args.imgsz < 1:
        parser.error("--batch and --imgsz must be positive integers")
    for path in (args.weights, args.data):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    return args


def select_device():
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_dataset(data_path):
    """Resolve split paths without changing the downloaded dataset YAML."""
    import yaml

    config = yaml.safe_load(data_path.read_text())
    root = (data_path.parent / config.get("path", ".")).resolve()
    for split in ("train", "val", "test"):
        relative_path = config.get(split)
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(f"Expected an image directory for '{split}' in {data_path}")
        image_dir = (root / relative_path).resolve()
        # Roboflow exports ../test/images even when test/ is beside data.yaml.
        if not image_dir.is_dir() and relative_path.startswith("../"):
            image_dir = (root / relative_path[3:]).resolve()
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} image directory: {image_dir}")
        config[split] = str(image_dir)
    config["path"] = str(root)
    test_labels = Path(config["test"]).parent / "labels"
    if not test_labels.is_dir() or not any(test_labels.glob("*.txt")):
        raise FileNotFoundError(f"Test labels not found: {test_labels}")
    return config


def evaluate(args):
    import yaml
    from ultralytics import YOLO

    weights = args.weights.resolve()
    data_path = args.data.resolve()
    config = load_dataset(data_path)
    device = args.device if args.device is not None else select_device()
    # Notebook layout: detectN/train/weights/best.pt -> detectN/test/.
    experiment_dir = weights.parents[2] if weights.parent.name == "weights" else weights.parent
    output = (args.output or experiment_dir).resolve()

    print(f"Checkpoint: {weights}")
    print(f"Test images: {config['test']}")
    print(f"Device: {device} | Batch: {args.batch} | Image size: {args.imgsz}")
    print(f"Output parent: {output}")

    model = YOLO(str(weights))
    # Use a temporary, absolute-path YAML so the current directory cannot
    # redirect the dataset. Keep the original export untouched.
    dataset_yaml = yaml.safe_dump(config, sort_keys=False)
    with TemporaryDirectory(prefix="hazmat-evaluation-") as temporary_dir:
        evaluation_data = Path(temporary_dir) / "data.yaml"
        evaluation_data.write_text(dataset_yaml)
        metrics = model.val(
            data=str(evaluation_data),
            split="test",
            fraction=1.0,
            device=device,
            batch=args.batch,
            imgsz=args.imgsz,
            project=str(output),
            name="test",
            exist_ok=False,
            plots=True,
            augment=False,
        )

    results_dir = Path(metrics.save_dir)
    report = {
        "weights": str(weights),
        "dataset": str(data_path),
        "test_images": config["test"],
        "split": "test",
        "device": device,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "metrics": {key: float(value) for key, value in metrics.results_dict.items()},
    }
    (results_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    (results_dir / "data.yaml").write_text(dataset_yaml)

    print("\nFull test-set results")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP@50:     {metrics.box.map50:.4f}")
    print(f"mAP@50-95:  {metrics.box.map:.4f}")
    print(f"Results saved to: {results_dir}")
    return metrics


if __name__ == "__main__":
    evaluate(parse_arguments())

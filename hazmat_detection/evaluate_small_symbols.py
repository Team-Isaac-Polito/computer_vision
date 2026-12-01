"""Generate controlled small-symbol test sets, then compare hazmat checkpoints.

From the repository root:
    python hazmat_detection/evaluate_small_symbols.py
    python hazmat_detection/evaluate_small_symbols.py --generate-only

Images are centered on gray 640 px canvases. The entire source image is
resized, preserving its context; no symbol is cropped out or enlarged.
"""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import yaml

from evaluate import HAZMAT_DIR, evaluate, load_dataset


IMAGE_SIZE = 640
SYMBOL_SIZES = (16, 24, 32, 48, 64, 96, 128)
DATASET_DIR = HAZMAT_DIR / "dataset/small_symbols"


def select_images(source_images, source_labels):
    """Use one common subset that can reach every target size without upscaling."""
    selected = []
    excluded = []
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    for image_path in sorted(source_images.iterdir()):
        if image_path.suffix.lower() not in extensions:
            continue
        label_path = source_labels / f"{image_path.stem}.txt"
        rows = label_path.read_text().splitlines() if label_path.is_file() else []
        rows = [row for row in rows if row.strip()]
        if len(rows) != 1:
            excluded.append({"image": image_path.name, "reason": "requires exactly one labeled symbol"})
            continue
        class_id, x, y, box_width, box_height = map(float, rows[0].split())
        if box_width <= 0 or box_height <= 0:
            raise ValueError(f"Invalid bounding box: {label_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        scale = max(SYMBOL_SIZES) / min(box_width * width, box_height * height)
        if scale > 1 or max(width, height) * scale > IMAGE_SIZE:
            excluded.append({"image": image_path.name, "reason": "128 px requires enlargement or cropping"})
            continue
        selected.append({
            "image": image_path.name,
            "label": [int(class_id), x, y, box_width, box_height],
            "width": width,
            "height": height,
        })
    if not selected:
        raise ValueError("No source images satisfy the experiment rules")
    return selected, excluded


def generate_datasets():
    """Write images, transformed annotations, evaluation YAMLs, and a manifest."""
    source_yaml = HAZMAT_DIR / "dataset/data.yaml"
    config = load_dataset(source_yaml)
    source_images = Path(config["test"])
    source_labels = source_images.parent / "labels"
    selected, excluded = select_images(source_images, source_labels)
    # Refuse to mix a new generation with an existing dataset.
    DATASET_DIR.mkdir(parents=True, exist_ok=False)
    for size in SYMBOL_SIZES:
        image_dir = DATASET_DIR / f"{size}px/images"
        label_dir = DATASET_DIR / f"{size}px/labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir()

    actual_sizes = {size: [] for size in SYMBOL_SIZES}
    for index, item in enumerate(selected, 1):
        class_id, x, y, box_width, box_height = item["label"]
        width, height = item["width"], item["height"]
        with Image.open(source_images / item["image"]) as source:
            source = source.convert("RGB")
            for size in SYMBOL_SIZES:
                scale = size / min(box_width * width, box_height * height)
                new_width = max(1, round(width * scale))
                new_height = max(1, round(height * scale))
                left = (IMAGE_SIZE - new_width) // 2
                top = (IMAGE_SIZE - new_height) // 2
                resized = source.resize((new_width, new_height), Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (114, 114, 114))
                canvas.paste(resized, (left, top))
                # Indexed filenames avoid collisions between different source extensions.
                stem = f"{index:04d}"
                size_dir = DATASET_DIR / f"{size}px"
                canvas.save(size_dir / "images" / f"{stem}.png")
                transformed = (
                    (left + x * new_width) / IMAGE_SIZE,
                    (top + y * new_height) / IMAGE_SIZE,
                    box_width * new_width / IMAGE_SIZE,
                    box_height * new_height / IMAGE_SIZE,
                )
                annotation = f"{class_id} " + " ".join(f"{value:.8f}" for value in transformed)
                (size_dir / "labels" / f"{stem}.txt").write_text(annotation + "\n")
                actual_sizes[size].append(min(box_width * new_width, box_height * new_height))
        if index % 100 == 0:
            print(f"Generated {index}/{len(selected)} source images at all sizes", flush=True)

    for size in SYMBOL_SIZES:
        size_config = dict(config)
        size_config["test"] = str(DATASET_DIR / f"{size}px/images")
        (DATASET_DIR / f"{size}px/data.yaml").write_text(yaml.safe_dump(size_config, sort_keys=False))

    manifest = {
        "source_dataset": str(source_yaml),
        "source_images": str(source_images),
        "canvas_size": IMAGE_SIZE,
        "background_rgb": [114, 114, 114],
        "target_short_sides_px": list(SYMBOL_SIZES),
        "selected_count": len(selected),
        "excluded_count": len(excluded),
        "class_counts": dict(Counter(item["label"][0] for item in selected)),
        "actual_short_sides_px": {
            size: {"min": min(values), "max": max(values)} for size, values in actual_sizes.items()
        },
        "selected": [{"generated_stem": f"{i:04d}", **item} for i, item in enumerate(selected, 1)],
        "excluded": excluded,
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Generated {len(selected)} images per size; excluded {len(excluded)} sources.", flush=True)


def compare_models(weights, device):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = HAZMAT_DIR / "runs/small_symbols" / timestamp
    output.mkdir(parents=True)
    rows = []
    for checkpoint in weights:
        run_name = checkpoint.parents[2].name
        for size in SYMBOL_SIZES:
            print(f"\nEvaluating {run_name}: {size} px symbols", flush=True)
            metrics = evaluate(SimpleNamespace(
                weights=checkpoint,
                data=DATASET_DIR / f"{size}px/data.yaml",
                output=output / run_name / f"{size}px",
                device=device,
                batch=16,
                imgsz=IMAGE_SIZE,
            ))
            rows.append({
                "run": run_name,
                "symbol_size_px": size,
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "map50": float(metrics.box.map50),
                "map50_95": float(metrics.box.map),
                "results_dir": str(metrics.save_dir),
            })
            # Save after each evaluation so completed results survive interruption.
            with (output / "comparison.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    plot_comparison(output / "comparison.csv")
    print(f"\nComparison saved to {output / 'comparison.csv'}", flush=True)
    return output


def plot_comparison(csv_path):
    """Plot both detection and localization quality against symbol size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with csv_path.open() as file:
        rows = list(csv.DictReader(file))
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, metric, title in zip(axes, ("map50", "map50_95"), ("mAP@50", "mAP@50–95")):
        for name in sorted({row["run"] for row in rows}):
            values = [row for row in rows if row["run"] == name]
            axis.plot([int(row["symbol_size_px"]) for row in values],
                      [100 * float(row[metric]) for row in values], marker="o", label=name)
        axis.set(title=title, xlabel="Symbol box shorter side (pixels)", ylim=(0, 100))
        axis.set_xticks(SYMBOL_SIZES)
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Score (%)")
    axes[1].legend()
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text())
    count = manifest["selected_count"]
    figure.suptitle(f"Small-symbol evaluation · same {count} test images · 640 px input")
    figure.tight_layout()
    figure.savefig(csv_path.with_suffix(".png"), dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate-only", action="store_true", help="Generate datasets without evaluating models.")
    parser.add_argument("--reuse-dataset", action="store_true", help="Evaluate previously generated datasets.")
    parser.add_argument("--device", default=None, help="Override automatic device selection: mps, cpu, or 0.")
    args = parser.parse_args()
    weights = sorted((HAZMAT_DIR / "runs").glob("detect*/train/weights/best.pt"))
    if not args.generate_only and not weights:
        parser.error("No best.pt checkpoints found in runs/detect*/train/weights/")
    if not args.reuse_dataset:
        generate_datasets()
    else:
        manifest = json.loads((DATASET_DIR / "manifest.json").read_text())
        if manifest["target_short_sides_px"] != list(SYMBOL_SIZES):
            parser.error("Existing dataset sizes do not match this experiment")
    if not args.generate_only:
        compare_models(weights, args.device)


if __name__ == "__main__":
    main()

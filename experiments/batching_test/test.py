import time
import csv
import os
import math
import glob
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# Config
# ============================================================

DATASET_DIR = "../../datasets/img2"   # change if needed
OUTPUT_DIR = "./patch_batch_timing_results"

MODEL_SPECS = [
    ("YOLOv8x", "../yolov8x.pt"),
    ("YOLOv8m", "../yolov8m.pt"),
    ("YOLOv8n", "../yolov8n.pt"),
]

PATCH_COUNTS = [4, 16, 64]

# 100+ repetitions, as requested
WARMUP_RUNS = 10
TIMED_RUNS = 120

# Set to None to use entire dataset, or an integer to limit for quicker testing
MAX_IMAGES = None

CONF = 0.25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


# ============================================================
# Utility
# ============================================================

def torch_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def list_images(dataset_dir, max_images=None):
    paths = []
    for ext in IMAGE_EXTS:
        paths.extend(glob.glob(os.path.join(dataset_dir, ext)))
    paths = sorted(paths)

    if max_images is not None:
        paths = paths[:max_images]

    if len(paths) == 0:
        raise FileNotFoundError(f"No images found in: {dataset_dir}")

    return paths


def make_stride_aligned_imgsz(h, w, stride=32, min_size=32):
    """
    Use the larger image dimension and round up to model stride.
    """
    size = max(int(h), int(w), int(min_size))
    size = int(math.ceil(size / stride) * stride)
    return size


def summarize_ms(values):
    arr = np.array(values, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
        "min_ms": float(np.min(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


# ============================================================
# Patching
# ============================================================

def factor_grid(n):
    """
    For 4,16,64 -> returns square grids:
      4  -> (2, 2)
      16 -> (4, 4)
      64 -> (8, 8)
    """
    s = int(round(math.sqrt(n)))
    if s * s != n:
        raise ValueError(f"Patch count {n} is not a perfect square.")
    return s, s


def split_into_grid_patches(img, patch_count):
    """
    Split image into patch_count rectangular patches using a square grid.
    Returns:
      patches: list of patch images
      coords: list of (x1, y1, x2, y2)
    """
    h, w = img.shape[:2]
    rows, cols = factor_grid(patch_count)

    xs = np.linspace(0, w, cols + 1, dtype=int)
    ys = np.linspace(0, h, rows + 1, dtype=int)

    patches = []
    coords = []

    for r in range(rows):
        for c in range(cols):
            x1, x2 = xs[c], xs[c + 1]
            y1, y2 = ys[r], ys[r + 1]
            patch = img[y1:y2, x1:x2]
            patches.append(patch)
            coords.append((x1, y1, x2, y2))

    return patches, coords


def build_patch_group_image(patches, patch_count):
    """
    Build one single composite image from all patches in their grid layout.
    This is NOT sequential inference; it creates one patch-group image.

    Returns:
      composite_img
    """
    rows, cols = factor_grid(patch_count)

    # Patch sizes can differ by 1 pixel because of boundary rounding.
    # Pad each cell to the maximum patch size so we can tile cleanly.
    max_h = max(p.shape[0] for p in patches)
    max_w = max(p.shape[1] for p in patches)

    canvas = np.zeros((rows * max_h, cols * max_w, 3), dtype=np.uint8)

    idx = 0
    for r in range(rows):
        for c in range(cols):
            patch = patches[idx]
            ph, pw = patch.shape[:2]

            y0 = r * max_h
            x0 = c * max_w
            canvas[y0:y0 + ph, x0:x0 + pw] = patch
            idx += 1

    return canvas


# ============================================================
# Inference timing
# ============================================================

def warmup_predict(model, input_data, imgsz, conf=0.25):
    for _ in range(WARMUP_RUNS):
        torch_sync()
        _ = model.predict(input_data, conf=conf, verbose=False, imgsz=imgsz)
        torch_sync()


def time_predict_single(model, input_data, imgsz, conf=0.25):
    torch_sync()
    t0 = time.perf_counter()
    _ = model.predict(input_data, conf=conf, verbose=False, imgsz=imgsz)
    torch_sync()
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0


def time_predict_many(model, input_data, imgsz, repeats, conf=0.25):
    times_ms = []
    for _ in range(repeats):
        dt = time_predict_single(model, input_data, imgsz=imgsz, conf=conf)
        times_ms.append(dt)
    return times_ms


# ============================================================
# Experiment
# ============================================================

def run_experiment_on_image(model, model_name, img_path, conf=0.25, repeats=120):
    img = cv2.imread(img_path)
    if img is None:
        raise RuntimeError(f"Failed to read image: {img_path}")

    h, w = img.shape[:2]
    rows = []

    # --------------------------------------------------------
    # 1) Full frame
    # --------------------------------------------------------
    full_imgsz = make_stride_aligned_imgsz(h, w)

    warmup_predict(model, img, imgsz=full_imgsz, conf=conf)
    full_times = time_predict_many(model, img, imgsz=full_imgsz, repeats=repeats, conf=conf)

    for t in full_times:
        rows.append({
            "model": model_name,
            "image_name": os.path.basename(img_path),
            "image_h": h,
            "image_w": w,
            "test_type": "full_frame",
            "patch_count": 1,
            "input_h": h,
            "input_w": w,
            "imgsz": full_imgsz,
            "latency_ms": t,
        })

    # --------------------------------------------------------
    # 2) Patch-group and 3) Batch inference
    # --------------------------------------------------------
    for patch_count in PATCH_COUNTS:
        patches, coords = split_into_grid_patches(img, patch_count)

        # patch-group: one composite image
        patch_group_img = build_patch_group_image(patches, patch_count)
        pg_h, pg_w = patch_group_img.shape[:2]
        pg_imgsz = make_stride_aligned_imgsz(pg_h, pg_w)

        warmup_predict(model, patch_group_img, imgsz=pg_imgsz, conf=conf)
        pg_times = time_predict_many(
            model,
            patch_group_img,
            imgsz=pg_imgsz,
            repeats=repeats,
            conf=conf
        )

        for t in pg_times:
            rows.append({
                "model": model_name,
                "image_name": os.path.basename(img_path),
                "image_h": h,
                "image_w": w,
                "test_type": "patch_group",
                "patch_count": patch_count,
                "input_h": pg_h,
                "input_w": pg_w,
                "imgsz": pg_imgsz,
                "latency_ms": t,
            })

        # batch inference: one batched predict() call with all patches together
        # All grid patches are approximately same size, so batching is valid here.
        # imgsz is chosen dynamically from patch size.
        ph0, pw0 = patches[0].shape[:2]
        batch_imgsz = make_stride_aligned_imgsz(ph0, pw0)

        warmup_predict(model, patches, imgsz=batch_imgsz, conf=conf)
        batch_times = time_predict_many(
            model,
            patches,
            imgsz=batch_imgsz,
            repeats=repeats,
            conf=conf
        )

        for t in batch_times:
            rows.append({
                "model": model_name,
                "image_name": os.path.basename(img_path),
                "image_h": h,
                "image_w": w,
                "test_type": "batch",
                "patch_count": patch_count,
                "input_h": ph0,
                "input_w": pw0,
                "imgsz": batch_imgsz,
                "latency_ms": t,
            })

    return rows


def save_raw_csv(rows, csv_path):
    header = [
        "model",
        "image_name",
        "image_h",
        "image_w",
        "test_type",
        "patch_count",
        "input_h",
        "input_w",
        "imgsz",
        "latency_ms",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def save_summary_csv(rows, csv_path):
    grouped = {}

    for r in rows:
        key = (
            r["model"],
            r["test_type"],
            r["patch_count"],
        )
        grouped.setdefault(key, []).append(r["latency_ms"])

    header = [
        "model",
        "test_type",
        "patch_count",
        "num_samples",
        "mean_ms",
        "std_ms",
        "min_ms",
        "p50_ms",
        "p90_ms",
        "p95_ms",
        "p99_ms",
        "max_ms",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for key in sorted(grouped.keys()):
            model, test_type, patch_count = key
            stats = summarize_ms(grouped[key])

            writer.writerow([
                model,
                test_type,
                patch_count,
                len(grouped[key]),
                stats["mean_ms"],
                stats["std_ms"],
                stats["min_ms"],
                stats["p50_ms"],
                stats["p90_ms"],
                stats["p95_ms"],
                stats["p99_ms"],
                stats["max_ms"],
            ])


def print_summary(rows):
    grouped = {}
    for r in rows:
        key = (r["model"], r["test_type"], r["patch_count"])
        grouped.setdefault(key, []).append(r["latency_ms"])

    print("\n================ SUMMARY ================\n")
    for key in sorted(grouped.keys()):
        model, test_type, patch_count = key
        stats = summarize_ms(grouped[key])

        print(f"{model:8s} | {test_type:11s} | patches={patch_count:2d} | "
              f"mean={stats['mean_ms']:.3f} ms | "
              f"p50={stats['p50_ms']:.3f} ms | "
              f"p90={stats['p90_ms']:.3f} ms | "
              f"p99={stats['p99_ms']:.3f} ms | "
              f"n={len(grouped[key])}")


# ============================================================
# Main
# ============================================================

def main():
    ensure_dir(OUTPUT_DIR)

    image_paths = list_images(DATASET_DIR, max_images=MAX_IMAGES)

    print(f"Device: {DEVICE}")
    print(f"Dataset dir: {DATASET_DIR}")
    print(f"Images found: {len(image_paths)}")
    print(f"Warmup runs: {WARMUP_RUNS}")
    print(f"Timed runs:  {TIMED_RUNS}")
    print(f"Patch counts: {PATCH_COUNTS}")
    print()

    all_rows = []

    for model_name, model_path in MODEL_SPECS:
        print(f"Loading {model_name} from {model_path} ...")
        model = YOLO(model_path)
        model.to(DEVICE)

        # one quick warmup on first image to initialize kernels/cache
        first_img = cv2.imread(image_paths[0])
        first_imgsz = make_stride_aligned_imgsz(first_img.shape[0], first_img.shape[1])
        warmup_predict(model, first_img, imgsz=first_imgsz, conf=CONF)

        for i, img_path in enumerate(image_paths[:2], start=1):
            print(f"[{model_name}] image {i}/{len(image_paths)}: {os.path.basename(img_path)}")
            rows = run_experiment_on_image(
                model=model,
                model_name=model_name,
                img_path=img_path,
                conf=CONF,
                repeats=TIMED_RUNS
            )
            all_rows.extend(rows)

    raw_csv = os.path.join(OUTPUT_DIR, "patch_vs_batch_raw.csv")
    summary_csv = os.path.join(OUTPUT_DIR, "patch_vs_batch_summary.csv")

    save_raw_csv(all_rows, raw_csv)
    save_summary_csv(all_rows, summary_csv)
    print_summary(all_rows)

    print("\nSaved:")
    print(f"  Raw results:     {raw_csv}")
    print(f"  Summary results: {summary_csv}")


if __name__ == "__main__":
    main()

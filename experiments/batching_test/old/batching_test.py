import os
import csv
import time
import math
import statistics
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# Config
# ============================================================
IMAGE_PATH = "../../datasets/img2/000001.jpg"   # one image only
CSV_PATH = "patching_vs_batching_16patches_results.csv"

MODEL_PATHS = [
    "../yolov8x.pt",
    "../yolov8m.pt",
    "../yolov8n.pt",
]

REPEATS = 30
WARMUP_ITERS = 5
CONF = 0.25

# 16 square patches only => 4x4
GRID_ROWS = 4
GRID_COLS = 4
PATCHES_PER_GROUP = 4   # make 4 groups total, each group has 4 patches


# ============================================================
# Utility
# ============================================================
def torch_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def dynamic_imgsz_from_shape(shape, stride=32):
    """
    Choose imgsz dynamically from actual input size.
    Uses max(H, W), rounded up to next multiple of stride.
    """
    h, w = shape[:2]
    s = max(h, w)
    return int(math.ceil(s / stride) * stride)


def crop_center_square(img):
    """
    Center-crop the input image to the largest possible square so that
    splitting into 4x4 gives 16 SQUARE patches.
    """
    h, w = img.shape[:2]
    side = min(h, w)

    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = img[y0:y0 + side, x0:x0 + side].copy()

    return cropped, (x0, y0, x0 + side, y0 + side)


def split_into_16_square_patches(img):
    """
    Assumes img is square.
    Returns 16 square patches in row-major order.
    """
    h, w = img.shape[:2]
    assert h == w, "Image must be square before splitting into square patches."
    assert h % GRID_ROWS == 0 and w % GRID_COLS == 0, (
        "Square crop size must be divisible by 4. "
        "Use an image with compatible dimensions or modify preprocessing."
    )

    ph = h // GRID_ROWS
    pw = w // GRID_COLS
    assert ph == pw, "Patch height and width must match."

    patches = []
    coords = []

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            y1 = r * ph
            y2 = y1 + ph
            x1 = c * pw
            x2 = x1 + pw

            patches.append(img[y1:y2, x1:x2].copy())
            coords.append((x1, y1, x2, y2))

    return patches, coords


def build_2x2_patch_group(patch_list_4):
    """
    Combine 4 same-sized square patches into one 2x2 composite image.

    Order:
      [0 1
       2 3]
    """
    assert len(patch_list_4) == 4, "Expected exactly 4 patches per group."

    h, w = patch_list_4[0].shape[:2]
    for p in patch_list_4:
        ph, pw = p.shape[:2]
        assert ph == h and pw == w, "All patches in a group must have same shape."

    canvas = np.zeros((2 * h, 2 * w, 3), dtype=patch_list_4[0].dtype)
    canvas[0:h, 0:w] = patch_list_4[0]
    canvas[0:h, w:2 * w] = patch_list_4[1]
    canvas[h:2 * h, 0:w] = patch_list_4[2]
    canvas[h:2 * h, w:2 * w] = patch_list_4[3]

    return canvas


def build_patch_groups_from_16(patches):
    """
    16 patches -> 4 patch groups.
    Grouping is contiguous in row-major order:
      group 0 = patches 0..3
      group 1 = patches 4..7
      group 2 = patches 8..11
      group 3 = patches 12..15
    """
    assert len(patches) == 16, "Expected exactly 16 patches."

    groups = []
    grouped_patch_indices = []

    for i in range(0, 16, PATCHES_PER_GROUP):
        patch_subset = patches[i:i + PATCHES_PER_GROUP]
        group_img = build_2x2_patch_group(patch_subset)
        groups.append(group_img)
        grouped_patch_indices.append(list(range(i, i + PATCHES_PER_GROUP)))

    return groups, grouped_patch_indices


def run_predict_once(model, images, imgsz, conf=0.25):
    """
    images can be:
      - a single numpy image
      - a list of numpy images (batch)
    """
    torch_sync()
    t0 = time.perf_counter()
    _ = model.predict(
        source=images,
        conf=conf,
        imgsz=imgsz,
        verbose=False,
        device=0 if torch.cuda.is_available() else "cpu",
        stream=False
    )
    torch_sync()
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0


def warmup_group_mode(model, group_images, warmup_iters, conf):
    for _ in range(warmup_iters):
        for g in group_images:
            imgsz = dynamic_imgsz_from_shape(g.shape)
            _ = run_predict_once(model, g, imgsz=imgsz, conf=conf)


def warmup_batch_mode(model, patches, warmup_iters, conf):
    for _ in range(warmup_iters):
        for i in range(0, 16, PATCHES_PER_GROUP):
            batch_imgs = patches[i:i + PATCHES_PER_GROUP]
            imgsz = dynamic_imgsz_from_shape(batch_imgs[0].shape)
            _ = run_predict_once(model, batch_imgs, imgsz=imgsz, conf=conf)


def time_group_mode(model, group_images, repeats, conf):
    """
    Patch-group mode:
      4 groups total
      each group is one composite image
      run 4 sequential predict() calls per repeat
    """
    per_repeat_totals = []
    per_repeat_group_calls = []

    for _ in range(repeats):
        total_ms = 0.0
        call_times = []

        for g in group_images:
            imgsz = dynamic_imgsz_from_shape(g.shape)
            dt = run_predict_once(model, g, imgsz=imgsz, conf=conf)
            total_ms += dt
            call_times.append(dt)

        per_repeat_totals.append(total_ms)
        per_repeat_group_calls.append(call_times)

    return per_repeat_totals, per_repeat_group_calls


def time_batch_mode(model, patches, repeats, conf):
    """
    Batch mode:
      16 patches split into 4 batches of 4 patches each
      each batch is passed in ONE predict() call
      run 4 batch calls per repeat
    """
    per_repeat_totals = []
    per_repeat_batch_calls = []

    for _ in range(repeats):
        total_ms = 0.0
        call_times = []

        for i in range(0, 16, PATCHES_PER_GROUP):
            batch_imgs = patches[i:i + PATCHES_PER_GROUP]
            imgsz = dynamic_imgsz_from_shape(batch_imgs[0].shape)
            dt = run_predict_once(model, batch_imgs, imgsz=imgsz, conf=conf)
            total_ms += dt
            call_times.append(dt)

        per_repeat_totals.append(total_ms)
        per_repeat_batch_calls.append(call_times)

    return per_repeat_totals, per_repeat_batch_calls


def summarize(vals):
    return {
        "mean_ms": statistics.mean(vals),
        "median_ms": statistics.median(vals),
        "min_ms": min(vals),
        "max_ms": max(vals),
        "std_ms": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
    }


def save_results_csv(rows, csv_path):
    header = [
        "model",
        "image_path",
        "orig_h",
        "orig_w",
        "square_crop_side",
        "patch_h",
        "patch_w",
        "group_h",
        "group_w",
        "repeats",
        "warmup_iters",
        "group_mode_mean_ms",
        "group_mode_median_ms",
        "group_mode_min_ms",
        "group_mode_max_ms",
        "group_mode_std_ms",
        "batch_mode_mean_ms",
        "batch_mode_median_ms",
        "batch_mode_min_ms",
        "batch_mode_max_ms",
        "batch_mode_std_ms",
        "batch_minus_group_mean_ms",
        "speedup_group_over_batch",
        "speedup_batch_over_group",
    ]

    write_header = not os.path.exists(csv_path)

    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)

        for row in rows:
            gm = row["group_summary"]
            bm = row["batch_summary"]

            batch_minus_group = bm["mean_ms"] - gm["mean_ms"]
            speedup_group_over_batch = bm["mean_ms"] / gm["mean_ms"] if gm["mean_ms"] > 0 else float("inf")
            speedup_batch_over_group = gm["mean_ms"] / bm["mean_ms"] if bm["mean_ms"] > 0 else float("inf")

            writer.writerow([
                row["model"],
                row["image_path"],
                row["orig_h"],
                row["orig_w"],
                row["square_crop_side"],
                row["patch_h"],
                row["patch_w"],
                row["group_h"],
                row["group_w"],
                row["repeats"],
                row["warmup_iters"],
                gm["mean_ms"],
                gm["median_ms"],
                gm["min_ms"],
                gm["max_ms"],
                gm["std_ms"],
                bm["mean_ms"],
                bm["median_ms"],
                bm["min_ms"],
                bm["max_ms"],
                bm["std_ms"],
                batch_minus_group,
                speedup_group_over_batch,
                speedup_batch_over_group,
            ])


def print_summary(row):
    gm = row["group_summary"]
    bm = row["batch_summary"]

    print("=" * 72)
    print(f"Model: {row['model']}")
    print(f"Image: {row['image_path']}")
    print(f"Original image size: {row['orig_h']} x {row['orig_w']}")
    print(f"Center square crop side: {row['square_crop_side']}")
    print(f"Patch size: {row['patch_h']} x {row['patch_w']}")
    print(f"Patch-group image size: {row['group_h']} x {row['group_w']}")
    print()

    print("Patch-group mode (4 composite images, sequential):")
    print(f"  mean   : {gm['mean_ms']:.3f} ms")
    print(f"  median : {gm['median_ms']:.3f} ms")
    print(f"  min    : {gm['min_ms']:.3f} ms")
    print(f"  max    : {gm['max_ms']:.3f} ms")
    print(f"  std    : {gm['std_ms']:.3f} ms")
    print()

    print("Batch mode (4 calls, each batch = 4 original patches):")
    print(f"  mean   : {bm['mean_ms']:.3f} ms")
    print(f"  median : {bm['median_ms']:.3f} ms")
    print(f"  min    : {bm['min_ms']:.3f} ms")
    print(f"  max    : {bm['max_ms']:.3f} ms")
    print(f"  std    : {bm['std_ms']:.3f} ms")
    print()

    diff = bm["mean_ms"] - gm["mean_ms"]
    if diff > 0:
        print(f"Patch-group mode is faster by {diff:.3f} ms on average.")
        print(f"Speedup (group over batch): {bm['mean_ms'] / gm['mean_ms']:.3f}x")
    else:
        print(f"Batch mode is faster by {-diff:.3f} ms on average.")
        print(f"Speedup (batch over group): {gm['mean_ms'] / bm['mean_ms']:.3f}x")
    print("=" * 72)
    print()


def main():
    if not Path(IMAGE_PATH).exists():
        raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise RuntimeError(f"Failed to read image: {IMAGE_PATH}")

    orig_h, orig_w = img.shape[:2]

    # Force 16 SQUARE patches by center-cropping to square first
    square_img, crop_xyxy = crop_center_square(img)
    sq_h, sq_w = square_img.shape[:2]

    if sq_h % 4 != 0:
        raise ValueError(
            f"Square crop side {sq_h} is not divisible by 4. "
            "Choose an image whose smaller side is divisible by 4, "
            "or add resizing/padding logic."
        )

    patches, patch_coords = split_into_16_square_patches(square_img)
    group_images, grouped_patch_indices = build_patch_groups_from_16(patches)

    patch_h, patch_w = patches[0].shape[:2]
    group_h, group_w = group_images[0].shape[:2]

    print(f"Loaded image: {IMAGE_PATH}")
    print(f"Original image size: {orig_h} x {orig_w}")
    print(f"Square crop box: {crop_xyxy}")
    print(f"Square crop size: {sq_h} x {sq_w}")
    print(f"Built {len(patches)} square patches of size {patch_h} x {patch_w}")
    print(f"Built {len(group_images)} patch-group images of size {group_h} x {group_w}")
    print()

    rows_for_csv = []

    for model_path in MODEL_PATHS:
        print(f"Loading model: {model_path}")
        model = YOLO(model_path)
        if torch.cuda.is_available():
            model.to("cuda")

        # Warm-up both paths
        warmup_group_mode(model, group_images, WARMUP_ITERS, CONF)
        warmup_batch_mode(model, patches, WARMUP_ITERS, CONF)

        # Time both paths
        group_totals, group_call_times = time_group_mode(
            model=model,
            group_images=group_images,
            repeats=REPEATS,
            conf=CONF,
        )

        batch_totals, batch_call_times = time_batch_mode(
            model=model,
            patches=patches,
            repeats=REPEATS,
            conf=CONF,
        )

        row = {
            "model": model_path,
            "image_path": IMAGE_PATH,
            "orig_h": orig_h,
            "orig_w": orig_w,
            "square_crop_side": sq_h,
            "patch_h": patch_h,
            "patch_w": patch_w,
            "group_h": group_h,
            "group_w": group_w,
            "repeats": REPEATS,
            "warmup_iters": WARMUP_ITERS,
            "group_summary": summarize(group_totals),
            "batch_summary": summarize(batch_totals),
        }

        rows_for_csv.append(row)
        print_summary(row)

    save_results_csv(rows_for_csv, CSV_PATH)
    print(f"Saved results to: {CSV_PATH}")


if __name__ == "__main__":
    main()

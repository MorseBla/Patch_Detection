import time
import cv2
import csv
import os
import math
import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# Helpers
# ============================================================

def torch_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def now_ms():
    return time.perf_counter() * 1000.0


def clamp_patch(cx, cy, pw, ph, W, H):
    x1 = int(round(cx - pw / 2))
    y1 = int(round(cy - ph / 2))
    x2 = x1 + int(round(pw))
    y2 = y1 + int(round(ph))

    if x1 < 0:
        x2 -= x1
        x1 = 0
    if x2 > W:
        x1 -= (x2 - W)
        x2 = W
    x1 = max(0, x1)

    if y1 < 0:
        y2 -= y1
        y1 = 0
    if y2 > H:
        y1 -= (y2 - H)
        y2 = H
    y1 = max(0, y1)

    if x2 <= x1:
        x2 = min(W, x1 + 1)
    if y2 <= y1:
        y2 = min(H, y1 + 1)

    return x1, y1, x2, y2


def expand_boxes_2x(boxes_xyxy, W, H):
    expanded = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        ex1, ey1, ex2, ey2 = clamp_patch(cx, cy, 2 * w, 2 * h, W, H)
        expanded.append((ex1, ey1, ex2, ey2))
    return expanded


def generate_random_rectangles(num_rects, W, H, seed=0,
                               min_w_frac=0.08, max_w_frac=0.22,
                               min_h_frac=0.08, max_h_frac=0.22):
    """
    Generate arbitrary rectangles on the image.
    Useful when you want timing isolated from the number of detections.
    """
    rng = np.random.default_rng(seed)
    rects = []

    for _ in range(num_rects):
        rw = int(rng.uniform(min_w_frac * W, max_w_frac * W))
        rh = int(rng.uniform(min_h_frac * H, max_h_frac * H))

        rw = max(8, min(rw, W))
        rh = max(8, min(rh, H))

        cx = rng.uniform(rw / 2, W - rw / 2)
        cy = rng.uniform(rh / 2, H - rh / 2)

        x1, y1, x2, y2 = clamp_patch(cx, cy, rw, rh, W, H)
        rects.append((x1, y1, x2, y2))

    return rects


def get_detected_rectangles(model, img_bgr, conf=0.25):
    """
    Initial full-frame detection to obtain object boxes, then expand 2x.
    """
    H, W = img_bgr.shape[:2]

    torch_sync()
    r0 = model.predict(img_bgr, conf=conf, verbose=False, imgsz=max(H, W))[0]
    torch_sync()

    if r0.boxes is None or len(r0.boxes) == 0:
        return []

    boxes = r0.boxes.xyxy.cpu().numpy()
    rects = expand_boxes_2x(boxes, W, H)
    return rects


def extract_patches(img, rects):
    patches = []
    for (x1, y1, x2, y2) in rects:
        patch = img[y1:y2, x1:x2]
        patches.append(patch)
    return patches


def build_composite_frame_grid(patches):
    """
    Packs patches into a roughly square grid canvas.
    Returns:
      composite_frame
      placements
    placements item:
      {
        "patch_id": i,
        "frame_xyxy": (x1,y1,x2,y2),
        "patch_shape": (h,w)
      }
    """
    if len(patches) == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8), []

    n = len(patches)
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))

    heights = [p.shape[0] for p in patches]
    widths = [p.shape[1] for p in patches]

    row_heights = [0] * rows
    col_widths = [0] * cols

    for i, p in enumerate(patches):
        r = i // cols
        c = i % cols
        h, w = p.shape[:2]
        row_heights[r] = max(row_heights[r], h)
        col_widths[c] = max(col_widths[c], w)

    canvas_h = sum(row_heights)
    canvas_w = sum(col_widths)

    frame = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    placements = []

    row_y = [0] * rows
    col_x = [0] * cols

    acc = 0
    for r in range(rows):
        row_y[r] = acc
        acc += row_heights[r]

    acc = 0
    for c in range(cols):
        col_x[c] = acc
        acc += col_widths[c]

    for i, patch in enumerate(patches):
        r = i // cols
        c = i % cols
        y = row_y[r]
        x = col_x[c]
        h, w = patch.shape[:2]

        frame[y:y+h, x:x+w] = patch
        placements.append({
            "patch_id": i,
            "frame_xyxy": (x, y, x + w, y + h),
            "patch_shape": (h, w),
        })

    return frame, placements


def summarize_ms(values):
    arr = np.array(values, dtype=float)
    return {
        "mean_ms": float(np.mean(arr)) if len(arr) else 0.0,
        "std_ms": float(np.std(arr)) if len(arr) else 0.0,
        "min_ms": float(np.min(arr)) if len(arr) else 0.0,
        "max_ms": float(np.max(arr)) if len(arr) else 0.0,
        "median_ms": float(np.median(arr)) if len(arr) else 0.0,
        "p90_ms": float(np.percentile(arr, 90)) if len(arr) else 0.0,
    }


# ============================================================
# Timing experiment
# ============================================================

def run_patching_vs_batching_once(model, img_bgr, rects_subset, conf=0.25):
    """
    Compare:
      A) composite patching:
         crop N patches -> tile into one composite frame -> infer once
      B) batch inference:
         crop N patches -> infer as a batch of N separate images

    Returns a dict with timings in ms.
    """
    # ------------------------------------------
    # Crop patches once for fair comparison
    # ------------------------------------------
    t0 = now_ms()
    patches = extract_patches(img_bgr, rects_subset)
    t1 = now_ms()
    patch_extract_ms = t1 - t0

    # ------------------------------------------
    # A) Composite patching
    # ------------------------------------------
    t2 = now_ms()
    composite_frame, placements = build_composite_frame_grid(patches)
    t3 = now_ms()
    composite_build_ms = t3 - t2

    composite_imgsz = max(composite_frame.shape[0], composite_frame.shape[1])

    torch_sync()
    t4 = now_ms()
    _ = model.predict(
        composite_frame,
        conf=conf,
        verbose=False,
        imgsz=composite_imgsz
    )[0]
    torch_sync()
    t5 = now_ms()
    composite_infer_ms = t5 - t4

    composite_total_ms = patch_extract_ms + composite_build_ms + composite_infer_ms

    # ------------------------------------------
    # B) Batch inference
    # ------------------------------------------
    # Ultralytics needs one imgsz for the whole batch call
    batch_imgsz = max(max(p.shape[0], p.shape[1]) for p in patches)

    torch_sync()
    t6 = now_ms()
    _ = model.predict(
        patches,
        conf=conf,
        verbose=False,
        imgsz=batch_imgsz,
        batch=len(patches)
    )
    torch_sync()
    t7 = now_ms()
    batch_infer_ms = t7 - t6

    batch_total_ms = patch_extract_ms + batch_infer_ms

    return {
        "num_rects": len(rects_subset),

        "patch_extract_ms": patch_extract_ms,

        "composite_build_ms": composite_build_ms,
        "composite_infer_ms": composite_infer_ms,
        "composite_total_ms": composite_total_ms,
        "composite_h": composite_frame.shape[0],
        "composite_w": composite_frame.shape[1],

        "batch_infer_ms": batch_infer_ms,
        "batch_total_ms": batch_total_ms,
        "batch_imgsz": batch_imgsz,

        "speedup_batch_over_composite_total":
            (composite_total_ms / batch_total_ms) if batch_total_ms > 0 else np.nan,
        "speedup_batch_over_composite_infer":
            (composite_infer_ms / batch_infer_ms) if batch_infer_ms > 0 else np.nan,
    }


def run_trials_for_count(model, img_bgr, rect_pool, num_rects, trials=20, conf=0.25, seed=0):
    """
    Runs multiple trials by sampling num_rects rectangles from rect_pool.
    """
    rng = np.random.default_rng(seed)
    all_rows = []

    if len(rect_pool) < num_rects:
        raise ValueError(
            f"Need at least {num_rects} rectangles, but only have {len(rect_pool)}."
        )

    for trial in range(trials):
        idx = rng.choice(len(rect_pool), size=num_rects, replace=False)
        rects_subset = [rect_pool[i] for i in idx]

        res = run_patching_vs_batching_once(model, img_bgr, rects_subset, conf=conf)
        res["trial"] = trial
        all_rows.append(res)

    return all_rows


# ============================================================
# CSV / printing
# ============================================================

def save_trial_csv(rows, csv_path):
    header = [
        "model",
        "rect_source",
        "num_rects",
        "trial",
        "patch_extract_ms",
        "composite_build_ms",
        "composite_infer_ms",
        "composite_total_ms",
        "composite_h",
        "composite_w",
        "batch_infer_ms",
        "batch_total_ms",
        "batch_imgsz",
        "speedup_batch_over_composite_total",
        "speedup_batch_over_composite_infer",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for row in rows:
            writer.writerow([
                row["model"],
                row["rect_source"],
                row["num_rects"],
                row["trial"],
                row["patch_extract_ms"],
                row["composite_build_ms"],
                row["composite_infer_ms"],
                row["composite_total_ms"],
                row["composite_h"],
                row["composite_w"],
                row["batch_infer_ms"],
                row["batch_total_ms"],
                row["batch_imgsz"],
                row["speedup_batch_over_composite_total"],
                row["speedup_batch_over_composite_infer"],
            ])


def build_summary_rows(all_rows):
    summary_rows = []

    by_key = {}
    for row in all_rows:
        key = (row["model"], row["rect_source"], row["num_rects"])
        by_key.setdefault(key, []).append(row)

    for (model_name, rect_source, num_rects), rows in by_key.items():
        def col(name):
            return [r[name] for r in rows]

        pe = summarize_ms(col("patch_extract_ms"))
        cb = summarize_ms(col("composite_build_ms"))
        ci = summarize_ms(col("composite_infer_ms"))
        ct = summarize_ms(col("composite_total_ms"))
        bi = summarize_ms(col("batch_infer_ms"))
        bt = summarize_ms(col("batch_total_ms"))
        st = summarize_ms(col("speedup_batch_over_composite_total"))
        si = summarize_ms(col("speedup_batch_over_composite_infer"))

        summary_rows.append({
            "model": model_name,
            "rect_source": rect_source,
            "num_rects": num_rects,

            "patch_extract_mean_ms": pe["mean_ms"],
            "patch_extract_std_ms": pe["std_ms"],

            "composite_build_mean_ms": cb["mean_ms"],
            "composite_build_std_ms": cb["std_ms"],

            "composite_infer_mean_ms": ci["mean_ms"],
            "composite_infer_std_ms": ci["std_ms"],

            "composite_total_mean_ms": ct["mean_ms"],
            "composite_total_std_ms": ct["std_ms"],

            "batch_infer_mean_ms": bi["mean_ms"],
            "batch_infer_std_ms": bi["std_ms"],

            "batch_total_mean_ms": bt["mean_ms"],
            "batch_total_std_ms": bt["std_ms"],

            "speedup_batch_over_composite_total_mean": st["mean_ms"],
            "speedup_batch_over_composite_infer_mean": si["mean_ms"],
        })

    return summary_rows


def save_summary_csv(summary_rows, csv_path):
    header = [
        "model",
        "rect_source",
        "num_rects",
        "patch_extract_mean_ms",
        "patch_extract_std_ms",
        "composite_build_mean_ms",
        "composite_build_std_ms",
        "composite_infer_mean_ms",
        "composite_infer_std_ms",
        "composite_total_mean_ms",
        "composite_total_std_ms",
        "batch_infer_mean_ms",
        "batch_infer_std_ms",
        "batch_total_mean_ms",
        "batch_total_std_ms",
        "speedup_batch_over_composite_total_mean",
        "speedup_batch_over_composite_infer_mean",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        for row in summary_rows:
            writer.writerow([
                row["model"],
                row["rect_source"],
                row["num_rects"],
                row["patch_extract_mean_ms"],
                row["patch_extract_std_ms"],
                row["composite_build_mean_ms"],
                row["composite_build_std_ms"],
                row["composite_infer_mean_ms"],
                row["composite_infer_std_ms"],
                row["composite_total_mean_ms"],
                row["composite_total_std_ms"],
                row["batch_infer_mean_ms"],
                row["batch_infer_std_ms"],
                row["batch_total_mean_ms"],
                row["batch_total_std_ms"],
                row["speedup_batch_over_composite_total_mean"],
                row["speedup_batch_over_composite_infer_mean"],
            ])


def print_summary(summary_rows):
    print("\n================ SUMMARY ================\n")
    for row in summary_rows:
        print(f"Model: {row['model']} | Source: {row['rect_source']} | Rectangles: {row['num_rects']}")
        print(f"  Patch extract mean (ms):     {row['patch_extract_mean_ms']:.3f}")
        print(f"  Composite build mean (ms):   {row['composite_build_mean_ms']:.3f}")
        print(f"  Composite infer mean (ms):   {row['composite_infer_mean_ms']:.3f}")
        print(f"  Composite total mean (ms):   {row['composite_total_mean_ms']:.3f}")
        print(f"  Batch infer mean (ms):       {row['batch_infer_mean_ms']:.3f}")
        print(f"  Batch total mean (ms):       {row['batch_total_mean_ms']:.3f}")
        print(f"  Batch speedup over composite total: {row['speedup_batch_over_composite_total_mean']:.3f}x")
        print(f"  Batch speedup over composite infer: {row['speedup_batch_over_composite_infer_mean']:.3f}x")
        print()


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    # -------------------------
    # Config
    # -------------------------
    image_path = "../../datasets/img2/000001.jpg"
    out_dir = "patching_vs_batching_results"
    os.makedirs(out_dir, exist_ok=True)

    conf = 0.25
    trials = 20
    rect_counts = [4, 8, 16]

    # Choose one:
    #   "detected" -> use initial full-frame detection boxes (expanded 2x)
    #   "random"   -> use arbitrary random rectangles
    rect_source = "random"

    # Need enough rectangles for the largest experiment
    max_rects_needed = max(rect_counts)

    # -------------------------
    # Load image
    # -------------------------
    F0 = cv2.imread(image_path)
    if F0 is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    H, W = F0.shape[:2]
    print(f"Image shape: {F0.shape}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    # -------------------------
    # Models
    # -------------------------
    models = [
        ("YOLOv8x", YOLO("yolov8x.pt")),
        ("YOLOv8m", YOLO("yolov8m.pt")),
        ("YOLOv8n", YOLO("yolov8n.pt")),
    ]

    if torch.cuda.is_available():
        for _, model in models:
            model.to("cuda")

    all_trial_rows = []

    for model_name, model in models:
        print(f"\n===================================================")
        print(f"Running model: {model_name}")
        print(f"===================================================\n")

        # ------------------------------------------
        # Warmup
        # ------------------------------------------
        print("Warmup...")
        _ = model.predict(F0, conf=conf, verbose=False, imgsz=max(H, W))[0]
        torch_sync()

        # ------------------------------------------
        # Rectangle pool
        # ------------------------------------------
        if rect_source == "detected":
            rect_pool = get_detected_rectangles(model, F0, conf=conf)

            # If not enough detections, fall back to random so script still runs
            if len(rect_pool) < max_rects_needed:
                print(
                    f"[WARN] Only found {len(rect_pool)} detected rectangles for {model_name}; "
                    f"falling back to random rectangles."
                )
                rect_pool = generate_random_rectangles(
                    num_rects=max_rects_needed * 4,
                    W=W,
                    H=H,
                    seed=0
                )
                actual_rect_source = "random_fallback"
            else:
                actual_rect_source = "detected"
        else:
            rect_pool = generate_random_rectangles(
                num_rects=max_rects_needed * 4,
                W=W,
                H=H,
                seed=0
            )
            actual_rect_source = "random"

        # ------------------------------------------
        # Run 4 / 8 / 16 rectangle tests
        # ------------------------------------------
        for num_rects in rect_counts:
            print(f"Running {num_rects}-rectangle experiment...")

            rows = run_trials_for_count(
                model=model,
                img_bgr=F0,
                rect_pool=rect_pool,
                num_rects=num_rects,
                trials=trials,
                conf=conf,
                seed=100 + num_rects
            )

            for r in rows:
                r["model"] = model_name
                r["rect_source"] = actual_rect_source

            all_trial_rows.extend(rows)

    # -------------------------
    # Save outputs
    # -------------------------
    trial_csv = os.path.join(out_dir, "patching_vs_batching_trials.csv")
    save_trial_csv(all_trial_rows, trial_csv)

    summary_rows = build_summary_rows(all_trial_rows)
    summary_csv = os.path.join(out_dir, "patching_vs_batching_summary.csv")
    save_summary_csv(summary_rows, summary_csv)

    print_summary(summary_rows)

    print(f"Saved trial CSV:   {trial_csv}")
    print(f"Saved summary CSV: {summary_csv}")

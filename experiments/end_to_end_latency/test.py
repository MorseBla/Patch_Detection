import time
import cv2
import numpy as np
import torch
import csv
import os
from ultralytics import YOLO

def torch_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def inference(model, img, conf):
    imgsz = img.shape[1]  # width is probably larger dimension
    torch_sync()
    t0 = time.perf_counter()
    _ = model.predict(img, conf=conf, verbose=False, imgsz=imgsz)[0]
    torch_sync()
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0  # ms

#split image into grid with num_patches rectangles
def split_into_grid(img, num_patches):
    H, W = img.shape[:2]
    g = int(np.ceil(np.sqrt(num_patches)))  # grid size

    # Compute boundaries to cover the whole image with g tiles per axis
    xs = np.linspace(0, W, g + 1, dtype=int)
    ys = np.linspace(0, H, g + 1, dtype=int)

    patches = []
    for r in range(g):
        for c in range(g):
            x1, x2 = xs[c], xs[c + 1]
            y1, y2 = ys[r], ys[r + 1]
            patch = img[y1:y2, x1:x2]
            patches.append((patch, (x1, y1, x2, y2)))
            if len(patches) >= num_patches:
                return patches

    return patches[:num_patches]

def run_grid_patch_test(model, model_name, F0, F1, num_patches=4, conf=0.25):
    """
    Output:
      - full_ms: full frame inference time (ms)
      - patch_each: list of FIRST 4 individual patch times (ms)
      - patch_cum: list of FIRST 4 cumulative response times (ms)
      - total_patch: cumulative time to finish ALL num_patches
      - speedup: full_ms / total_patch
    """
    # Warmup 
    inference(model, F0, conf)

    # Baseline: whole frame on frame 1 
    full_ms = inference(model, F1, conf)

    # Generate N patches on frame 1 
    patches = split_into_grid(F1, num_patches)

    all_patch_each = []
    all_patch_cum = []

    torch_sync()
    t_start = time.perf_counter()

    for patch, _xyxy in patches:
        imgsz = patch.shape[1]  # width of patch

        torch_sync()
        t0 = time.perf_counter()
        _ = model.predict(patch, conf=conf, verbose=False, imgsz=imgsz)[0]
        torch_sync()
        t1 = time.perf_counter()

        dt = (t1 - t0) * 1000.0
        all_patch_each.append(dt)

        cum = (t1 - t_start) * 1000.0
        all_patch_cum.append(cum)

    total_patch_ms = all_patch_cum[-1] if all_patch_cum else 0.0

    # only first 4 patches are stored in patch_each/patch_cum
    first4_each = (all_patch_each + [np.nan]*4)[:4]
    first4_cum  = (all_patch_cum  + [np.nan]*4)[:4]

    speedup = full_ms / max(1e-9, total_patch_ms)

    return {
        "model": model_name,
        "full_ms": full_ms,
        "patch_each": first4_each,     
        "patch_cum": first4_cum,       
        "total_patch": total_patch_ms, 
        "speedup": speedup,
        "num_patches": num_patches,    
    }

def save_to_csv(result, csv_file):
    header = [
        "model",
        "full_frame_ms",
        "patch1_ms","patch2_ms","patch3_ms","patch4_ms",
        "cum_patch1_ms","cum_patch2_ms","cum_patch3_ms","cum_patch4_ms",
        "total_patch_ms",
        "speedup",
    ]

    write_header = not os.path.exists(csv_file)

    with open(csv_file, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)

        w.writerow([
            result["model"],
            result["full_ms"],
            *result["patch_each"],
            *result["patch_cum"],
            result["total_patch"],
            result["speedup"],
        ])

def print_result(res):
    print(res["model"], f"(num_patches={res['num_patches']})")
    print(f"Full frame inference (ms): {res['full_ms']:.3f}")

    print("Patch inference times (ms) [first 4]:")
    for i, t in enumerate(res["patch_each"], 1):
        print(f"  Patch {i}: {t:.3f}")

    print("Cumulative response times (ms) [first 4]:")
    for i, t in enumerate(res["patch_cum"], 1):
        print(f"  Finish patch {i}: {t:.3f}")

    print(f"Total time for ALL {res['num_patches']} patches (ms): {res['total_patch']:.3f}")
    print(f"Speedup (full / total_patches): {res['speedup']:.3f}")
    print()

# config 
NUM_PATCHES = 4 # <-- change to 4, 16, 25, ...
CSV_FILE = "patch_results.csv"
CONF = 0.25

# models 
model1 = YOLO("yolov8x.pt")
model2 = YOLO("yolov8m.pt")
model3 = YOLO("yolov8n.pt")

if torch.cuda.is_available():
    model1.to("cuda")
    model2.to("cuda")
    model3.to("cuda")

# frames 
F0 = cv2.imread("../../datasets/img1/000001.jpg")
F1 = cv2.imread("../../datasets/img1/000006.jpg")

# test run 
res1 = run_grid_patch_test(model1, "YOLOv8x", F0, F1, num_patches=NUM_PATCHES, conf=CONF)
print_result(res1)
save_to_csv(res1, CSV_FILE)

res2 = run_grid_patch_test(model2, "YOLOv8m", F0, F1, num_patches=NUM_PATCHES, conf=CONF)
print_result(res2)
save_to_csv(res2, CSV_FILE)

res3 = run_grid_patch_test(model3, "YOLOv8n", F0, F1, num_patches=NUM_PATCHES, conf=CONF)
print_result(res3)
save_to_csv(res3, CSV_FILE)

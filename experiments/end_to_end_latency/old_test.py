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


def infer_with_size(model, img, conf):
    imgsz = img.shape[1]  # width of image
    #print(imgsz)
    #print("Size of image full")
    torch_sync()
    t0 = time.perf_counter()
    _ = model.predict(img, conf=conf, verbose=False, imgsz=imgsz)[0]
    torch_sync()
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0  # ms


def split_into_quarters(img):
    H, W = img.shape[:2]
    hm = H // 2
    wm = W // 2

    return [
        ("TL", img[0:hm, 0:wm]),
        ("TR", img[0:hm, wm:W]),
        ("BL", img[hm:H, 0:wm]),
        ("BR", img[hm:H, wm:W]),
    ]


def run_quarter_patch_test(model, model_name, F0, F1, conf=0.25):

    # warmup
    infer_with_size(model, F0, conf)

    # full frame baseline
    full_ms = infer_with_size(model, F1, conf)

    patches = split_into_quarters(F1)

    patch_each = []
    patch_cum = []

    torch_sync()
    t_start = time.perf_counter()

    for name, patch in patches:

        imgsz = patch.shape[1]
        #print(imgsz)
        #print("Size of image patch")
        torch_sync()
        t0 = time.perf_counter()
        _ = model.predict(patch, conf=conf, verbose=False, imgsz=imgsz)[0]
        torch_sync()
        t1 = time.perf_counter()

        dt = (t1 - t0) * 1000.0
        patch_each.append(dt)

        cum = (t1 - t_start) * 1000.0
        patch_cum.append(cum)

    total_patch = patch_cum[-1]

    speedup = full_ms / max(1e-9, total_patch)

    return {
        "model": model_name,
        "full_ms": full_ms,
        "patch_each": patch_each,
        "patch_cum": patch_cum,
        "total_patch": total_patch,
        "speedup": speedup
    }


def save_to_csv(result, csv_file):

    header = [
        "model",
        "full_frame_ms",
        "patch1_ms","patch2_ms","patch3_ms","patch4_ms",
        "cum_patch1_ms","cum_patch2_ms","cum_patch3_ms","cum_patch4_ms",
        "total_patch_ms",
        "speedup"
    ]

    write_header = not os.path.exists(csv_file)

    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)

        if write_header:
            writer.writerow(header)

        writer.writerow([
            result["model"],
            result["full_ms"],
            *result["patch_each"],
            *result["patch_cum"],
            result["total_patch"],
            result["speedup"]
        ])


def print_result(res):

    print(res["model"])
    print(f"Full frame inference (ms): {res['full_ms']:.3f}")

    print("Patch inference times (ms):")
    for i, t in enumerate(res["patch_each"], 1):
        print(f"  Patch {i}: {t:.3f}")

    print("Cumulative response times (ms):")
    for i, t in enumerate(res["patch_cum"], 1):
        print(f"  Finish patch {i}: {t:.3f}")

    print(f"Total patch time (ms): {res['total_patch']:.3f}")
    print(f"Speedup (full / patches): {res['speedup']:.3f}")
    print()


# -------------------------
# Load models
# -------------------------

model1 = YOLO("yolov8x.pt")
model2 = YOLO("yolov8m.pt")
model3 = YOLO("yolov8n.pt")

if torch.cuda.is_available():
    model1.to("cuda")
    model2.to("cuda")
    model3.to("cuda")


# -------------------------
# Load images
# -------------------------

F0 = cv2.imread("../../datasets/img1/000001.jpg")
F1 = cv2.imread("../../datasets/img1/000006.jpg")

csv_file = "patch_results.csv"


# -------------------------
# Run tests
# -------------------------

res1 = run_quarter_patch_test(model1, "YOLOv8x", F0, F1)
print_result(res1)
save_to_csv(res1, csv_file)

res2 = run_quarter_patch_test(model2, "YOLOv8m", F0, F1)
print_result(res2)
save_to_csv(res2, csv_file)

res3 = run_quarter_patch_test(model3, "YOLOv8n", F0, F1)
print_result(res3)
save_to_csv(res3, csv_file)

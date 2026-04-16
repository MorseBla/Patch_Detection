import time
import numpy as np
import torch
from ultralytics import YOLO
def torch_sync(): 
    if torch.cuda.is_available(): torch.cuda.synchronize()

def measure_inference(model, img, imgsize, runs=50, warmup=10):
    # Warmup
    for _ in range(warmup):
        _ = model.predict(img, verbose=False)[0]
    torch_sync()

    times = []

    for _ in range(runs):
        torch_sync()
        t0 = time.perf_counter()
        _ = model.predict(img, verbose=False, imgsz=imgsize)[0]
        torch_sync()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)

    times = np.array(times)
    return {
        "avg_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p90_ms": float(np.percentile(times, 90))
    }

def main():
    model = YOLO("yolov8n.pt")   # change to m/l/x if desired
    if torch.cuda.is_available():
        model.to("cuda")

    print("GPU:", torch.cuda.is_available())

    # Two different raw image sizes
    img_small = np.zeros((240, 320, 3), dtype=np.uint8)
    img_large = np.zeros((1080, 1920, 3), dtype=np.uint8)

    print("\nTesting SMALL image, 512 imgsz:", img_small.shape)
    small_stats = measure_inference(model, img_small, 512)
    print(small_stats)

    print("\nTesting LARGE image, 512 imgsz:", img_large.shape)
    large_stats = measure_inference(model, img_large, 512)
    print(large_stats)
    ratio = large_stats["avg_ms"] / max(1e-9, small_stats["avg_ms"])
    print("-----------------------")    
    print(f"Large / Small avg ratio: {ratio:.3f}x")
    print("-----------------------")    

    print("\nTesting SMALL image, 128 imgsz:", img_small.shape)
    small_stats = measure_inference(model, img_small, 128)
    print(small_stats)

    print("\nTesting SMALL image, 1024 imgsz:", img_large.shape)
    large_stats = measure_inference(model, img_small, 1024)
    print(large_stats)
    ratio = large_stats["avg_ms"] / max(1e-9, small_stats["avg_ms"])
    print("-----------------------")    
    print(f"1024/ 128 avg ratio: {ratio:.3f}x")
    print("-----------------------")    

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
from ultralytics import YOLO


# ============================================================
# Configuration
# ============================================================
DATASET_DIR = "../../datasets/MOT17-04"
#DATASET_DIR = "../../datasets/MOT17-02"
IMG_DIR = os.path.join(DATASET_DIR, "img1")
GT_PATH = os.path.join(DATASET_DIR, "gt", "gt.txt")
MODEL_PATH = "../yolov8m.pt"
OUTPUT_DIR = "hotspot_results"

# GT filtering
TARGET_GT_CLASS = 1          # MOT pedestrians usually class 1
MIN_VISIBILITY = 0.0

# New-object definition
IGNORE_FRAME_1_OBJECTS = True
REQUIRE_EDGE_ENTRY = True
EDGE_MARGIN = 80             # px from border to count as entry region

# Hotspot generation
EXPAND_SCALE = 1.8
EXPAND_PAD = 24
MERGE_IOU_THR = 0.08
MERGE_CENTER_FRAC = 0.70

# Scheduling
MIN_INTERVAL = 1             # highest priority hotspot runs every frame
MAX_INTERVAL = 8             # lowest priority hotspot runs every 8 frames
MAX_INTERVAL = 4             # lowest priority hotspot runs every 8 frames

# Detection
CONF_THRESH = 0.25
IOU_THRESH = 0.45
IMGSZ = 640
PERSON_ONLY = True           # keep only YOLO COCO class 0 = person
PERSON_ONLY = False 

# Accuracy evaluation
MATCH_IOU_THRESH = 0.5
MAX_DETECTION_DELAY = 3 # event counted if detected within K frames
MAX_DETECTION_DELAY = 10 # event counted if detected within K frames

# Output
SAVE_VIS_EVERY = 1


# ============================================================
# Data classes
# ============================================================
@dataclass
class NewObjectEvent:
    frame: int
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    w: float
    h: float
    cx: float
    cy: float
    gt_class: int
    visibility: float


@dataclass
class Hotspot:
    hotspot_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    width: int
    height: int
    area: int
    count: int
    priority: int
    interval: int
    event_track_ids: List[int]
    event_frames: List[int]
    avg_visibility: float


# ============================================================
# Utility
# ============================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def list_images_sorted(img_dir: str) -> List[str]:
    files = [
        os.path.join(img_dir, f)
        for f in os.listdir(img_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    ]
    files.sort()
    return files


def iou_xyxy(a: Tuple[float, float, float, float],
             b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_iou(a: Tuple[float, float, float, float],
                b: Tuple[float, float, float, float]) -> float:
    return iou_xyxy(a, b)


def center_distance(a: Tuple[float, float, float, float],
                    b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    acx = 0.5 * (ax1 + ax2)
    acy = 0.5 * (ay1 + ay2)
    bcx = 0.5 * (bx1 + bx2)
    bcy = 0.5 * (by1 + by2)
    return math.hypot(acx - bcx, acy - bcy)


def is_near_edge(x1: float, y1: float, x2: float, y2: float,
                 img_w: int, img_h: int, edge_margin: int) -> bool:
    return (
        x1 <= edge_margin or
        y1 <= edge_margin or
        x2 >= img_w - edge_margin or
        y2 >= img_h - edge_margin
    )


def expand_box_xyxy(
    box: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    scale: float = 1.8,
    min_pad: int = 24,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    new_w = max(w * scale, w + 2 * min_pad)
    new_h = max(h * scale, h + 2 * min_pad)

    nx1 = int(round(clamp(cx - new_w / 2.0, 0, img_w - 1)))
    ny1 = int(round(clamp(cy - new_h / 2.0, 0, img_h - 1)))
    nx2 = int(round(clamp(cx + new_w / 2.0, 1, img_w)))
    ny2 = int(round(clamp(cy + new_h / 2.0, 1, img_h)))

    nx2 = max(nx2, nx1 + 1)
    ny2 = max(ny2, ny1 + 1)
    return nx1, ny1, nx2, ny2


def union_boxes(boxes: List[Tuple[float, float, float, float]]) -> Tuple[int, int, int, int]:
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.5) -> List[int]:
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        iw = np.maximum(0.0, xx2 - xx1)
        ih = np.maximum(0.0, yy2 - yy1)
        inter = iw * ih
        union = areas[i] + areas[order[1:]] - inter
        ious = np.where(union > 0, inter / union, 0.0)

        inds = np.where(ious <= iou_thr)[0]
        order = order[inds + 1]

    return keep


# ============================================================
# Parse MOT GT
# ============================================================
def parse_mot_gt(
    gt_path: str,
    img_w: int,
    img_h: int,
    target_gt_class: Optional[int] = 1,
    min_visibility: float = 0.0,
    ignore_frame_1_objects: bool = True,
    require_edge_entry: bool = True,
    edge_margin: int = 80,
) -> List[NewObjectEvent]:
    """
    MOT format:
    frame, id, x, y, w, h, conf/mark, class, visibility

    Defines "new object" as the FIRST appearance of each track ID,
    with optional filtering:
      - ignore frame 1 objects
      - require first appearance near image edge
    """
    first_by_track: Dict[int, NewObjectEvent] = {}

    with open(gt_path, "r") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue

            parts = raw.split(",")
            if len(parts) < 9:
                continue

            frame = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            gt_class = int(float(parts[7]))
            visibility = float(parts[8])

            if target_gt_class is not None and gt_class != target_gt_class:
                continue
            if visibility < min_visibility:
                continue
            if ignore_frame_1_objects and frame == 1:
                continue

            x1 = clamp(x, 0, img_w - 1)
            y1 = clamp(y, 0, img_h - 1)
            x2 = clamp(x + w, 1, img_w)
            y2 = clamp(y + h, 1, img_h)

            if x2 <= x1 or y2 <= y1:
                continue

            if require_edge_entry and not is_near_edge(x1, y1, x2, y2, img_w, img_h, edge_margin):
                continue

            if track_id not in first_by_track or frame < first_by_track[track_id].frame:
                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)
                first_by_track[track_id] = NewObjectEvent(
                    frame=frame,
                    track_id=track_id,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    w=x2 - x1,
                    h=y2 - y1,
                    cx=cx,
                    cy=cy,
                    gt_class=gt_class,
                    visibility=visibility,
                )

    events = list(first_by_track.values())
    events.sort(key=lambda e: (e.frame, e.track_id))
    return events


# ============================================================
# Build hotspots
# ============================================================
def merge_events_into_hotspots(
    events: List[NewObjectEvent],
    img_w: int,
    img_h: int,
    expand_scale: float,
    expand_pad: int,
    merge_iou_thr: float,
    merge_center_frac: float,
) -> List[Dict]:
    clusters: List[Dict] = []

    for ev in events:
        box = expand_box_xyxy(
            (ev.x1, ev.y1, ev.x2, ev.y2),
            img_w=img_w,
            img_h=img_h,
            scale=expand_scale,
            min_pad=expand_pad,
        )

        matched_idx = None
        best_score = -1e9

        for i, c in enumerate(clusters):
            cbox = c["box"]
            overlap = iou_xyxy(box, cbox)

            cx1, cy1, cx2, cy2 = cbox
            diag = max(math.hypot(cx2 - cx1, cy2 - cy1), 1.0)
            dist = center_distance(box, cbox)
            dist_ratio = dist / diag

            if overlap >= merge_iou_thr or dist_ratio <= merge_center_frac:
                score = overlap - 0.25 * dist_ratio
                if score > best_score:
                    best_score = score
                    matched_idx = i

        if matched_idx is None:
            clusters.append({
                "box": box,
                "events": [ev],
            })
        else:
            c = clusters[matched_idx]
            c["events"].append(ev)
            merged = union_boxes([c["box"], box])
            c["box"] = (
                int(clamp(merged[0], 0, img_w - 1)),
                int(clamp(merged[1], 0, img_h - 1)),
                int(clamp(merged[2], 1, img_w)),
                int(clamp(merged[3], 1, img_h)),
            )

    return clusters


def assign_priorities_and_intervals(
    clusters: List[Dict],
    min_interval: int,
    max_interval: int,
) -> List[Hotspot]:
    if not clusters:
        return []

    counts = [len(c["events"]) for c in clusters]
    cmin = min(counts)
    cmax = max(counts)

    hotspots = []
    for idx, c in enumerate(clusters):
        x1, y1, x2, y2 = c["box"]
        count = len(c["events"])
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)
        area = width * height

        norm = 1.0 if cmax == cmin else (count - cmin) / (cmax - cmin)

        priority = 1 + int(round(norm * 4.0))
        priority = max(1, min(5, priority))

        interval = int(round(max_interval - norm * (max_interval - min_interval)))
        interval = max(min_interval, min(max_interval, interval))

        hotspots.append(
            Hotspot(
                hotspot_id=idx,
                x1=int(x1),
                y1=int(y1),
                x2=int(x2),
                y2=int(y2),
                width=int(width),
                height=int(height),
                area=int(area),
                count=int(count),
                priority=int(priority),
                interval=int(interval),
                event_track_ids=[e.track_id for e in c["events"]],
                event_frames=[e.frame for e in c["events"]],
                avg_visibility=float(np.mean([e.visibility for e in c["events"]])),
            )
        )

    hotspots.sort(key=lambda h: (-h.count, h.area, h.hotspot_id))
    for i, h in enumerate(hotspots):
        h.hotspot_id = i

    return hotspots


# ============================================================
# Save hotspot outputs
# ============================================================
def save_hotspots_json(hotspots: List[Hotspot], out_path: str) -> None:
    with open(out_path, "w") as f:
        json.dump([asdict(h) for h in hotspots], f, indent=2)


def save_hotspot_visualization(frame_path: str, hotspots: List[Hotspot], out_path: str) -> None:
    img = cv2.imread(frame_path)
    if img is None:
        return

    for h in hotspots:
        color = (int(40 + 35 * h.priority), int(255 - 30 * h.priority), 80)
        cv2.rectangle(img, (h.x1, h.y1), (h.x2, h.y2), color, 2)
        txt = f"id={h.hotspot_id} p={h.priority} n={h.count} int={h.interval}"
        cv2.putText(
            img,
            txt,
            (h.x1, max(18, h.y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(out_path, img)


def compute_oracle_coverage(events: List[NewObjectEvent], hotspots: List[Hotspot]) -> Dict:
    covered = 0
    by_hotspot = {h.hotspot_id: 0 for h in hotspots}

    for ev in events:
        hit = False
        for h in hotspots:
            if h.x1 <= ev.cx <= h.x2 and h.y1 <= ev.cy <= h.y2:
                hit = True
                by_hotspot[h.hotspot_id] += 1
        if hit:
            covered += 1

    total = len(events)
    return {
        "num_new_object_events": total,
        "num_events_covered_by_any_hotspot": covered,
        "coverage_ratio": covered / total if total > 0 else 0.0,
        "covered_events_per_hotspot": by_hotspot,
    }


# ============================================================
# YOLOv8 detection
# ============================================================
class YOLOHotspotDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    def detect_crop(
        self,
        crop_bgr: np.ndarray,
        offset_x: int,
        offset_y: int,
        conf: float,
        iou: float,
        imgsz: int,
        person_only: bool = True,
    ) -> List[Dict]:
        if crop_bgr is None or crop_bgr.size == 0:
            return []

        results = self.model.predict(
            source=crop_bgr,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            verbose=False,
        )

        detections = []
        if not results:
            return detections

        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return detections

        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)

        for box, score, cls_id in zip(xyxy, confs, classes):
            if person_only and cls_id != 0:
                continue

            x1, y1, x2, y2 = box.tolist()
            detections.append({
                "x1": float(x1 + offset_x),
                "y1": float(y1 + offset_y),
                "x2": float(x2 + offset_x),
                "y2": float(y2 + offset_y),
                "score": float(score),
                "class_id": int(cls_id),
            })

        return detections


# ============================================================
# Replay using scheduled hotspots
# ============================================================
def run_hotspot_detection_on_frame(
    img_bgr: np.ndarray,
    frame_idx_1based: int,
    hotspots: List[Hotspot],
    detector: YOLOHotspotDetector,
    next_due: Dict[int, int],
) -> Tuple[List[Dict], List[int]]:
    frame_detections: List[Dict] = []
    fired_hotspots: List[int] = []

    for h in hotspots:
        if frame_idx_1based < next_due[h.hotspot_id]:
            continue

        crop = img_bgr[h.y1:h.y2, h.x1:h.x2]
        dets = detector.detect_crop(
            crop_bgr=crop,
            offset_x=h.x1,
            offset_y=h.y1,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            imgsz=IMGSZ,
            person_only=PERSON_ONLY,
        )

        for d in dets:
            d["hotspot_id"] = h.hotspot_id
            d["frame"] = frame_idx_1based
            d["hotspot_priority"] = h.priority
            d["hotspot_interval"] = h.interval

        frame_detections.extend(dets)
        fired_hotspots.append(h.hotspot_id)
        next_due[h.hotspot_id] = frame_idx_1based + h.interval

    if not frame_detections:
        return [], fired_hotspots

    boxes = np.array([[d["x1"], d["y1"], d["x2"], d["y2"]] for d in frame_detections], dtype=np.float32)
    scores = np.array([d["score"] for d in frame_detections], dtype=np.float32)
    keep = nms_numpy(boxes, scores, iou_thr=0.5)
    frame_detections = [frame_detections[i] for i in keep]

    return frame_detections, fired_hotspots


def draw_frame_result(
    img_bgr: np.ndarray,
    frame_idx: int,
    hotspots: List[Hotspot],
    fired_hotspots: List[int],
    detections: List[Dict],
) -> np.ndarray:
    out = img_bgr.copy()

    for h in hotspots:
        color = (80, 80, 80)
        thickness = 1
        if h.hotspot_id in fired_hotspots:
            color = (0, 255, 255)
            thickness = 2

        cv2.rectangle(out, (h.x1, h.y1), (h.x2, h.y2), color, thickness)
        txt = f"H{h.hotspot_id}|p{h.priority}|i{h.interval}"
        cv2.putText(
            out,
            txt,
            (h.x1, max(18, h.y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    for d in detections:
        x1 = int(round(d["x1"]))
        y1 = int(round(d["y1"]))
        x2 = int(round(d["x2"]))
        y2 = int(round(d["y2"]))
        score = d["score"]
        h_id = d["hotspot_id"]

        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            out,
            f"{score:.2f} H{h_id}",
            (x1, max(18, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(
        out,
        f"frame={frame_idx}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


# ============================================================
# Accuracy / latency evaluation
# ============================================================
def evaluate_new_object_detection(
    replay_results: List[Dict],
    events: List[NewObjectEvent],
    match_iou_thresh: float = 0.5,
    max_detection_delay: int = 3,
) -> Dict:
    """
    For each new-object event at frame f:
      search detections in frames [f, f + max_detection_delay]
      if any detection overlaps event GT box with IoU >= threshold:
          count detected, record latency
    """
    detections_by_frame = {
        entry["frame"]: entry["detections"]
        for entry in replay_results
    }

    detected_count = 0
    missed_count = 0
    latencies = []
    per_event = []

    for ev in events:
        matched = False
        matched_frame = None
        matched_iou = 0.0

        for f in range(ev.frame, ev.frame + max_detection_delay + 1):
            frame_dets = detections_by_frame.get(f, [])
            best_iou_this_frame = 0.0

            for det in frame_dets:
                iou = compute_iou(
                    (ev.x1, ev.y1, ev.x2, ev.y2),
                    (det["x1"], det["y1"], det["x2"], det["y2"]),
                )
                if iou > best_iou_this_frame:
                    best_iou_this_frame = iou

            if best_iou_this_frame >= match_iou_thresh:
                matched = True
                matched_frame = f
                matched_iou = best_iou_this_frame
                break

        if matched:
            latency = matched_frame - ev.frame
            detected_count += 1
            latencies.append(latency)
            per_event.append({
                "track_id": ev.track_id,
                "event_frame": ev.frame,
                "detected": True,
                "matched_frame": matched_frame,
                "latency_frames": latency,
                "matched_iou": matched_iou,
                "bbox": [ev.x1, ev.y1, ev.x2, ev.y2],
            })
        else:
            missed_count += 1
            per_event.append({
                "track_id": ev.track_id,
                "event_frame": ev.frame,
                "detected": False,
                "matched_frame": None,
                "latency_frames": None,
                "matched_iou": 0.0,
                "bbox": [ev.x1, ev.y1, ev.x2, ev.y2],
            })

    total = len(events)
    recall = detected_count / total if total > 0 else 0.0
    miss_rate = missed_count / total if total > 0 else 0.0

    latency_hist = {}
    for lat in latencies:
        latency_hist[lat] = latency_hist.get(lat, 0) + 1

    metrics = {
        "num_new_object_events": total,
        "num_detected_within_delay": detected_count,
        "num_missed_within_delay": missed_count,
        "new_object_recall": recall,
        "new_object_miss_rate": miss_rate,
        "max_detection_delay_frames": max_detection_delay,
        "match_iou_threshold": match_iou_thresh,
        "latency_frames_mean": float(np.mean(latencies)) if latencies else None,
        "latency_frames_median": float(np.median(latencies)) if latencies else None,
        "latency_histogram": latency_hist,
        "per_event": per_event,
    }
    return metrics


# ============================================================
# Replay
# ============================================================
def replay_sequence(
    img_paths: List[str],
    hotspots: List[Hotspot],
    detector: YOLOHotspotDetector,
    output_dir: str,
    events: List[NewObjectEvent],
) -> Dict:
    vis_dir = os.path.join(output_dir, "replay_vis")
    ensure_dir(vis_dir)

    replay_results = []
    next_due = {h.hotspot_id: 1 for h in hotspots}

    total_hotspot_runs = 0
    total_frames = len(img_paths)

    start = time.perf_counter()

    for i, img_path in enumerate(img_paths, start=1):
        if (i % 100 == 0):
            print(i) 
        img = cv2.imread(img_path)
        if img is None:
            continue

        frame_dets, fired = run_hotspot_detection_on_frame(
            img_bgr=img,
            frame_idx_1based=i,
            hotspots=hotspots,
            detector=detector,
            next_due=next_due,
        )

        total_hotspot_runs += len(fired)

        replay_results.append({
            "frame": i,
            "image_path": img_path,
            "fired_hotspots": fired,
            "num_detections": len(frame_dets),
            "detections": frame_dets,
        })

        if SAVE_VIS_EVERY > 0 and ((i - 1) % SAVE_VIS_EVERY == 0):
            vis = draw_frame_result(img, i, hotspots, fired, frame_dets)
            cv2.imwrite(os.path.join(vis_dir, f"{i:06d}.jpg"), vis)

    elapsed = time.perf_counter() - start

    replay_summary = {
        "num_frames": total_frames,
        "num_hotspots": len(hotspots),
        "total_hotspot_invocations": total_hotspot_runs,
        "avg_hotspots_run_per_frame": total_hotspot_runs / total_frames if total_frames > 0 else 0.0,
        "elapsed_sec": elapsed,
        "fps_effective_including_io": total_frames / elapsed if elapsed > 0 else 0.0,
    }

    with open(os.path.join(output_dir, "replay_detections.json"), "w") as f:
        json.dump(replay_results, f, indent=2)

    accuracy_metrics = evaluate_new_object_detection(
        replay_results=replay_results,
        events=events,
        match_iou_thresh=MATCH_IOU_THRESH,
        max_detection_delay=MAX_DETECTION_DELAY,
    )

    with open(os.path.join(output_dir, "accuracy_metrics.json"), "w") as f:
        json.dump(accuracy_metrics, f, indent=2)

    combined_summary = {
        **replay_summary,
        "accuracy": {
            "num_new_object_events": accuracy_metrics["num_new_object_events"],
            "num_detected_within_delay": accuracy_metrics["num_detected_within_delay"],
            "num_missed_within_delay": accuracy_metrics["num_missed_within_delay"],
            "new_object_recall": accuracy_metrics["new_object_recall"],
            "new_object_miss_rate": accuracy_metrics["new_object_miss_rate"],
            "latency_frames_mean": accuracy_metrics["latency_frames_mean"],
            "latency_frames_median": accuracy_metrics["latency_frames_median"],
        }
    }

    with open(os.path.join(output_dir, "replay_summary.json"), "w") as f:
        json.dump(combined_summary, f, indent=2)

    return combined_summary


# ============================================================
# Main
# ============================================================
def main():
    ensure_dir(OUTPUT_DIR)

    if not os.path.isdir(IMG_DIR):
        raise FileNotFoundError(f"Image directory not found: {IMG_DIR}")
    if not os.path.isfile(GT_PATH):
        raise FileNotFoundError(f"GT file not found: {GT_PATH}")
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    img_paths = list_images_sorted(IMG_DIR)
    if not img_paths:
        raise RuntimeError(f"No images found in {IMG_DIR}")

    first_img = cv2.imread(img_paths[0])
    if first_img is None:
        raise RuntimeError(f"Could not read first image: {img_paths[0]}")
    img_h, img_w = first_img.shape[:2]

    print("[1/4] Parsing gt and extracting new-object events...")
    events = parse_mot_gt(
        gt_path=GT_PATH,
        img_w=img_w,
        img_h=img_h,
        target_gt_class=TARGET_GT_CLASS,
        min_visibility=MIN_VISIBILITY,
        ignore_frame_1_objects=IGNORE_FRAME_1_OBJECTS,
        require_edge_entry=REQUIRE_EDGE_ENTRY,
        edge_margin=EDGE_MARGIN,
    )
    print(f"Found {len(events)} new-object events.")

    print("[2/4] Building hotspots from full video gt...")
    clusters = merge_events_into_hotspots(
        events=events,
        img_w=img_w,
        img_h=img_h,
        expand_scale=EXPAND_SCALE,
        expand_pad=EXPAND_PAD,
        merge_iou_thr=MERGE_IOU_THR,
        merge_center_frac=MERGE_CENTER_FRAC,
    )
    hotspots = assign_priorities_and_intervals(
        clusters=clusters,
        min_interval=MIN_INTERVAL,
        max_interval=MAX_INTERVAL,
    )
    print(f"Built {len(hotspots)} hotspots.")

    save_hotspots_json(hotspots, os.path.join(OUTPUT_DIR, "hotspots.json"))
    save_hotspot_visualization(img_paths[0], hotspots, os.path.join(OUTPUT_DIR, "hotspots_overlay.jpg"))

    oracle_coverage = compute_oracle_coverage(events, hotspots)
    with open(os.path.join(OUTPUT_DIR, "hotspot_coverage.json"), "w") as f:
        json.dump(oracle_coverage, f, indent=2)

    print("[3/4] Loading YOLO model...")
    detector = YOLOHotspotDetector(MODEL_PATH)

    print("[4/4] Replaying sequence with scheduled hotspot-only detection...")
    replay_summary = replay_sequence(
        img_paths=img_paths,
        hotspots=hotspots,
        detector=detector,
        output_dir=OUTPUT_DIR,
        events=events,
    )

    final_summary = {
        "dataset_dir": DATASET_DIR,
        "img_dir": IMG_DIR,
        "gt_path": GT_PATH,
        "model_path": MODEL_PATH,
        "num_images": len(img_paths),
        "image_width": img_w,
        "image_height": img_h,
        "num_new_object_events": len(events),
        "num_hotspots": len(hotspots),
        "oracle_coverage": oracle_coverage,
        "replay_summary": replay_summary,
        "settings": {
            "TARGET_GT_CLASS": TARGET_GT_CLASS,
            "MIN_VISIBILITY": MIN_VISIBILITY,
            "IGNORE_FRAME_1_OBJECTS": IGNORE_FRAME_1_OBJECTS,
            "REQUIRE_EDGE_ENTRY": REQUIRE_EDGE_ENTRY,
            "EDGE_MARGIN": EDGE_MARGIN,
            "EXPAND_SCALE": EXPAND_SCALE,
            "EXPAND_PAD": EXPAND_PAD,
            "MERGE_IOU_THR": MERGE_IOU_THR,
            "MERGE_CENTER_FRAC": MERGE_CENTER_FRAC,
            "MIN_INTERVAL": MIN_INTERVAL,
            "MAX_INTERVAL": MAX_INTERVAL,
            "CONF_THRESH": CONF_THRESH,
            "IOU_THRESH": IOU_THRESH,
            "IMGSZ": IMGSZ,
            "PERSON_ONLY": PERSON_ONLY,
            "MATCH_IOU_THRESH": MATCH_IOU_THRESH,
            "MAX_DETECTION_DELAY": MAX_DETECTION_DELAY,
        }
    }

    with open(os.path.join(OUTPUT_DIR, "final_summary.json"), "w") as f:
        json.dump(final_summary, f, indent=2)

    print("Done.")
    print(f"Saved results to: {OUTPUT_DIR}")
    print("Important outputs:")
    print(f"  hotspots.json")
    print(f"  hotspots_overlay.jpg")
    print(f"  hotspot_coverage.json")
    print(f"  replay_detections.json")
    print(f"  accuracy_metrics.json")
    print(f"  replay_summary.json")
    print(f"  final_summary.json")


if __name__ == "__main__":
    main()

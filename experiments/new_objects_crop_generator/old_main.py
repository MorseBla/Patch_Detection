#!/usr/bin/env python3
"""
Build hotspot patches for new-object entry regions and evaluate their hit rate.

Pipeline
--------
1) Calibration phase (first 10s):
   - Run full-frame YOLO tracking on frames.
   - Record first appearance location of each tracked object.
   - Keep first appearances near the image edges.
   - Build hotspot patches from spatial bins with enough entry events.
   - Assign priority levels from observed event frequency.

2) Evaluation phase (remaining 20s):
   - Run full-frame tracking to obtain "ground truth" new-object entry events.
   - Simulate scanning hotspot patches at different rates based on priority.
   - Measure hit rate: how often the scheduled hotspot scans catch the new entry.

This version also saves annotated images for:
- calibration full-frame detections
- evaluation full-frame GT detections
- evaluation patch-scan detections

Example
-------
python build_new_object_hotspots.py \
    --frames_dir ../../datasets/img1 \
    --model yolov8x.pt \
    --fps 20 \
    --out_dir hotspot_results \
    --save_visualizations
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


# ---------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------

@dataclass
class EntryEvent:
    frame_idx: int
    track_id: int
    cls_id: int
    conf: float
    x1: int
    y1: int
    x2: int
    y2: int
    cx: float
    cy: float
    zone: str


@dataclass
class HotspotPatch:
    patch_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    zone: str
    count: int
    priority: str
    scan_every_n_frames: int
    event_frames: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--frames_dir", type=str, required=True)
    p.add_argument("--model", type=str, default="yolov8x.pt")
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--calibration_seconds", type=float, default=10.0)
    p.add_argument("--evaluation_seconds", type=float, default=20.0)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--edge_margin_frac", type=float, default=0.12)
    p.add_argument("--grid_cols", type=int, default=8)
    p.add_argument("--grid_rows", type=int, default=6)
    p.add_argument("--min_events_per_hotspot", type=int, default=2)
    p.add_argument("--patch_expand_frac", type=float, default=0.08)
    p.add_argument("--save_visualizations", action="store_true")
    p.add_argument("--out_dir", type=str, default="hotspot_results")
    return p.parse_args()


def load_frame_paths(frames_dir: str) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    files = [p for p in Path(frames_dir).iterdir() if p.suffix.lower() in exts]
    files.sort(key=lambda p: int(p.stem))
    if not files:
        raise FileNotFoundError(f"No image frames found in {frames_dir}")
    return files


def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(1, min(x2, w))
    y2 = max(1, min(y2, h))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)
    return x1, y1, x2, y2


def bbox_center(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def point_in_box(cx: float, cy: float, box: Tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= cx < x2 and y1 <= cy < y2


def box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def zone_for_point(cx: float, cy: float, w: int, h: int, edge_margin_frac: float) -> str | None:
    mx = edge_margin_frac * w
    my = edge_margin_frac * h

    left = cx < mx
    right = cx > (w - mx)
    top = cy < my
    bottom = cy > (h - my)

    tags = []
    if left:
        tags.append("left")
    if right:
        tags.append("right")
    if top:
        tags.append("top")
    if bottom:
        tags.append("bottom")

    if not tags:
        return None
    return "+".join(tags)


def crop_image(img: np.ndarray, box: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2]


def save_json(path: Path, data: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------

def draw_detections(
    frame: np.ndarray,
    detections: List[Dict],
    color: Tuple[int, int, int] = (0, 255, 0),
    show_track_id: bool = True,
    show_cls: bool = True,
) -> np.ndarray:
    vis = frame.copy()

    for d in detections:
        x1, y1, x2, y2 = d["xyxy"]
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        label_parts = []
        if show_track_id and "track_id" in d:
            label_parts.append(f"id={d['track_id']}")
        if show_cls and "cls_id" in d:
            label_parts.append(f"cls={d['cls_id']}")
        if "conf" in d:
            label_parts.append(f"{d['conf']:.2f}")
        label = " ".join(label_parts)

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        if label:
            cv2.putText(
                vis,
                label,
                (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    return vis


def draw_hotspots(frame: np.ndarray, patches: List[HotspotPatch]) -> np.ndarray:
    vis = frame.copy()
    color_map = {
        "high": (0, 0, 255),
        "medium": (0, 165, 255),
        "low": (0, 255, 255),
    }
    for p in patches:
        color = color_map.get(p.priority, (255, 255, 255))
        cv2.rectangle(vis, (p.x1, p.y1), (p.x2, p.y2), color, 2)
        label = f"id={p.patch_id} {p.priority} cnt={p.count} every={p.scan_every_n_frames}"
        cv2.putText(
            vis,
            label,
            (p.x1, max(15, p.y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


# ---------------------------------------------------------------------
# Detection / tracking
# ---------------------------------------------------------------------

def run_tracking_on_frame(
    model: YOLO,
    frame: np.ndarray,
    persist: bool = True,
    imgsz: int = 1280,
    conf: float = 0.25,
    iou: float = 0.5,
) -> List[Dict]:
    results = model.track(
        source=frame,
        persist=persist,
        tracker="bytetrack.yaml",
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        verbose=False,
    )

    res = results[0]
    dets: List[Dict] = []

    if res.boxes is None or res.boxes.xyxy is None:
        return dets

    xyxy = res.boxes.xyxy.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy() if res.boxes.cls is not None else np.zeros(len(xyxy))
    confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else np.ones(len(xyxy))

    ids = None
    if hasattr(res.boxes, "id") and res.boxes.id is not None:
        ids = res.boxes.id.cpu().numpy()

    for i, box in enumerate(xyxy):
        if ids is None:
            continue

        x1, y1, x2, y2 = map(float, box)
        dets.append(
            {
                "track_id": int(ids[i]),
                "cls_id": int(cls[i]),
                "conf": float(confs[i]),
                "xyxy": (x1, y1, x2, y2),
            }
        )

    return dets


def detect_in_patch(
    model: YOLO,
    frame: np.ndarray,
    patch_box: Tuple[int, int, int, int],
    imgsz: int,
    conf: float,
    iou: float,
) -> List[Dict]:
    patch = crop_image(frame, patch_box)
    results = model.predict(
        source=patch,
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        verbose=False,
    )
    res = results[0]
    out: List[Dict] = []

    if res.boxes is None or res.boxes.xyxy is None:
        return out

    xyxy = res.boxes.xyxy.cpu().numpy()
    cls = res.boxes.cls.cpu().numpy() if res.boxes.cls is not None else np.zeros(len(xyxy))
    confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else np.ones(len(xyxy))

    px1, py1, _, _ = patch_box
    for i, box in enumerate(xyxy):
        x1, y1, x2, y2 = map(float, box)
        out.append(
            {
                "cls_id": int(cls[i]),
                "conf": float(confs[i]),
                "xyxy_global": (x1 + px1, y1 + py1, x2 + px1, y2 + py1),
            }
        )

    return out


# ---------------------------------------------------------------------
# Phase 1: collect first-appearance events
# ---------------------------------------------------------------------

def collect_entry_events(
    model: YOLO,
    frame_paths: List[Path],
    imgsz: int,
    conf: float,
    iou: float,
    edge_margin_frac: float,
    save_dir: Path | None = None,
) -> Tuple[List[EntryEvent], int, int]:
    seen_track_ids: set[int] = set()
    entry_events: List[EntryEvent] = []

    first = read_image(frame_paths[0])
    h, w = first.shape[:2]

    for frame_idx, frame_path in enumerate(frame_paths):
        frame = read_image(frame_path)
        dets = run_tracking_on_frame(model, frame, persist=True, imgsz=imgsz, conf=conf, iou=iou)

        new_edge_track_ids = set()

        for d in dets:
            tid = d["track_id"]
            if tid in seen_track_ids:
                continue

            x1f, y1f, x2f, y2f = d["xyxy"]
            cx, cy = bbox_center(x1f, y1f, x2f, y2f)
            zone = zone_for_point(cx, cy, w, h, edge_margin_frac)

            seen_track_ids.add(tid)

            if zone is None:
                continue

            new_edge_track_ids.add(tid)

            entry_events.append(
                EntryEvent(
                    frame_idx=frame_idx,
                    track_id=tid,
                    cls_id=d["cls_id"],
                    conf=d["conf"],
                    x1=int(round(x1f)),
                    y1=int(round(y1f)),
                    x2=int(round(x2f)),
                    y2=int(round(y2f)),
                    cx=cx,
                    cy=cy,
                    zone=zone,
                )
            )

        if save_dir is not None:
            vis = draw_detections(frame, dets, color=(0, 255, 0))
            for d in dets:
                if d["track_id"] in new_edge_track_ids:
                    x1, y1, x2, y2 = map(int, d["xyxy"])
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        vis,
                        "NEW_EDGE",
                        (x1, max(15, y1 - 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )
            cv2.imwrite(str(save_dir / f"{frame_path.stem}.jpg"), vis)

    return entry_events, w, h


# ---------------------------------------------------------------------
# Phase 2: create hotspot patches
# ---------------------------------------------------------------------

def build_hotspots_from_events(
    events: List[EntryEvent],
    frame_w: int,
    frame_h: int,
    grid_cols: int,
    grid_rows: int,
    min_events_per_hotspot: int,
    patch_expand_frac: float,
) -> List[HotspotPatch]:
    if not events:
        return []

    cell_w = frame_w / grid_cols
    cell_h = frame_h / grid_rows

    bins: Dict[Tuple[int, int, str], List[EntryEvent]] = {}

    for ev in events:
        gx = min(grid_cols - 1, max(0, int(ev.cx / cell_w)))
        gy = min(grid_rows - 1, max(0, int(ev.cy / cell_h)))
        key = (gx, gy, ev.zone)
        bins.setdefault(key, []).append(ev)

    patches: List[HotspotPatch] = []
    patch_id = 0

    for (gx, gy, zone), group in sorted(bins.items(), key=lambda kv: len(kv[1]), reverse=True):
        if len(group) < min_events_per_hotspot:
            continue

        xs1 = [ev.x1 for ev in group]
        ys1 = [ev.y1 for ev in group]
        xs2 = [ev.x2 for ev in group]
        ys2 = [ev.y2 for ev in group]

        x1 = min(xs1)
        y1 = min(ys1)
        x2 = max(xs2)
        y2 = max(ys2)

        pad_x = int(round((x2 - x1) * patch_expand_frac + frame_w * 0.02))
        pad_y = int(round((y2 - y1) * patch_expand_frac + frame_h * 0.02))
        x1, y1, x2, y2 = clamp_box(x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y, frame_w, frame_h)

        patches.append(
            HotspotPatch(
                patch_id=patch_id,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                zone=zone,
                count=len(group),
                priority="",
                scan_every_n_frames=0,
                event_frames=sorted(ev.frame_idx for ev in group),
            )
        )
        patch_id += 1

    if not patches:
        return []

    counts = np.array([p.count for p in patches], dtype=np.float32)
    hi = np.percentile(counts, 67)
    med = np.percentile(counts, 34)

    for p in patches:
        if p.count >= hi:
            p.priority = "high"
            p.scan_every_n_frames = 1
        elif p.count >= med:
            p.priority = "medium"
            p.scan_every_n_frames = 2
        else:
            p.priority = "low"
            p.scan_every_n_frames = 4

    return patches


# ---------------------------------------------------------------------
# Phase 3: evaluation ground truth
# ---------------------------------------------------------------------

def collect_eval_ground_truth(
    model: YOLO,
    frame_paths: List[Path],
    imgsz: int,
    conf: float,
    iou: float,
    patches: List[HotspotPatch],
    edge_margin_frac: float,
    save_dir: Path | None = None,
) -> Dict[int, List[EntryEvent]]:
    patch_boxes = {p.patch_id: (p.x1, p.y1, p.x2, p.y2) for p in patches}
    per_patch_events: Dict[int, List[EntryEvent]] = {p.patch_id: [] for p in patches}

    seen_track_ids: set[int] = set()

    if not frame_paths:
        return per_patch_events

    first = read_image(frame_paths[0])
    h, w = first.shape[:2]

    for frame_idx, frame_path in enumerate(frame_paths):
        frame = read_image(frame_path)
        dets = run_tracking_on_frame(model, frame, persist=True, imgsz=imgsz, conf=conf, iou=iou)

        new_track_ids = set()

        for d in dets:
            tid = d["track_id"]
            if tid in seen_track_ids:
                continue
            seen_track_ids.add(tid)
            new_track_ids.add(tid)

            x1f, y1f, x2f, y2f = d["xyxy"]
            cx, cy = bbox_center(x1f, y1f, x2f, y2f)

            ev = EntryEvent(
                frame_idx=frame_idx,
                track_id=tid,
                cls_id=d["cls_id"],
                conf=d["conf"],
                x1=int(round(x1f)),
                y1=int(round(y1f)),
                x2=int(round(x2f)),
                y2=int(round(y2f)),
                cx=cx,
                cy=cy,
                zone=zone_for_point(cx, cy, w, h, edge_margin_frac=edge_margin_frac) or "interior",
            )

            for patch_id, box in patch_boxes.items():
                if point_in_box(cx, cy, box):
                    per_patch_events[patch_id].append(ev)

        if save_dir is not None:
            vis = draw_detections(frame, dets, color=(0, 255, 0))

            for d in dets:
                if d["track_id"] in new_track_ids:
                    x1, y1, x2, y2 = map(int, d["xyxy"])
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        vis,
                        "NEW_GT",
                        (x1, max(15, y1 - 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 255),
                        1,
                        cv2.LINE_AA,
                    )

            for p in patches:
                cv2.rectangle(vis, (p.x1, p.y1), (p.x2, p.y2), (255, 255, 0), 1)
                cv2.putText(
                    vis,
                    f"patch {p.patch_id} {p.priority}",
                    (p.x1, max(15, p.y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imwrite(str(save_dir / f"{frame_path.stem}.jpg"), vis)

    return per_patch_events


# ---------------------------------------------------------------------
# Phase 4: evaluation hit rate
# ---------------------------------------------------------------------

def evaluate_hit_rate(
    model: YOLO,
    frame_paths: List[Path],
    patches: List[HotspotPatch],
    gt_events_per_patch: Dict[int, List[EntryEvent]],
    imgsz: int,
    conf: float,
    iou: float,
    hit_iou_threshold: float = 0.10,
    max_detection_delay_frames: int = 2,
    save_dir: Path | None = None,
) -> Dict:
    patch_map = {p.patch_id: p for p in patches}

    results = {
        "per_patch": {},
        "overall": {
            "gt_total": 0,
            "hits": 0,
            "misses": 0,
            "hit_rate": 0.0,
        },
    }

    scan_frames_per_patch: Dict[int, set[int]] = {}
    n = len(frame_paths)
    for p in patches:
        scan_frames_per_patch[p.patch_id] = set(range(0, n, p.scan_every_n_frames))

    scanned_dets: Dict[Tuple[int, int], List[Dict]] = {}

    for frame_idx, frame_path in enumerate(frame_paths):
        frame = read_image(frame_path)
        vis = frame.copy() if save_dir is not None else None

        for p in patches:
            if frame_idx in scan_frames_per_patch[p.patch_id]:
                patch_box = (p.x1, p.y1, p.x2, p.y2)
                scanned_dets[(p.patch_id, frame_idx)] = detect_in_patch(
                    model=model,
                    frame=frame,
                    patch_box=patch_box,
                    imgsz=imgsz,
                    conf=conf,
                    iou=iou,
                )

                if vis is not None:
                    cv2.rectangle(vis, (p.x1, p.y1), (p.x2, p.y2), (255, 255, 0), 2)
                    cv2.putText(
                        vis,
                        f"SCAN patch={p.patch_id} {p.priority}",
                        (p.x1, max(15, p.y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

                    for det in scanned_dets[(p.patch_id, frame_idx)]:
                        x1, y1, x2, y2 = map(int, det["xyxy_global"])
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(
                            vis,
                            f"patchdet cls={det['cls_id']} {det['conf']:.2f}",
                            (x1, max(15, y2 + 15)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (255, 0, 0),
                            1,
                            cv2.LINE_AA,
                        )

        if save_dir is not None:
            cv2.imwrite(str(save_dir / f"{frame_path.stem}.jpg"), vis)

    total_gt = 0
    total_hits = 0

    for pid, patch in patch_map.items():
        patch_gt = gt_events_per_patch.get(pid, [])
        gt_total = len(patch_gt)
        hits = 0

        for ev in patch_gt:
            gt_box = (ev.x1, ev.y1, ev.x2, ev.y2)
            matched = False

            for f in range(ev.frame_idx, min(ev.frame_idx + max_detection_delay_frames + 1, n)):
                if f not in scan_frames_per_patch[pid]:
                    continue

                dets = scanned_dets.get((pid, f), [])
                for det in dets:
                    if det["cls_id"] != ev.cls_id:
                        continue
                    det_box = tuple(map(int, det["xyxy_global"]))
                    if box_iou(gt_box, det_box) >= hit_iou_threshold:
                        matched = True
                        break
                if matched:
                    break

            if matched:
                hits += 1

        misses = gt_total - hits
        hit_rate = hits / gt_total if gt_total > 0 else 0.0

        results["per_patch"][pid] = {
            "patch": asdict(patch),
            "gt_total": gt_total,
            "hits": hits,
            "misses": misses,
            "hit_rate": hit_rate,
        }

        total_gt += gt_total
        total_hits += hits

    results["overall"]["gt_total"] = total_gt
    results["overall"]["hits"] = total_hits
    results["overall"]["misses"] = total_gt - total_hits
    results["overall"]["hit_rate"] = total_hits / total_gt if total_gt > 0 else 0.0

    return results


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = load_frame_paths(args.frames_dir)
    total_frames = len(frame_paths)

    calib_frames = int(round(args.calibration_seconds * args.fps))
    eval_frames = int(round(args.evaluation_seconds * args.fps))

    if calib_frames + eval_frames > total_frames:
        raise ValueError(
            f"Requested {calib_frames + eval_frames} frames total, but only found {total_frames}."
        )

    calibration_paths = frame_paths[:calib_frames]
    evaluation_paths = frame_paths[calib_frames:calib_frames + eval_frames]

    calib_vis_dir = out_dir / "calibration_frames"
    eval_gt_vis_dir = out_dir / "evaluation_fullframe_gt"
    eval_patch_vis_dir = out_dir / "evaluation_patch_scans"

    if args.save_visualizations:
        calib_vis_dir.mkdir(parents=True, exist_ok=True)
        eval_gt_vis_dir.mkdir(parents=True, exist_ok=True)
        eval_patch_vis_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] total frames: {total_frames}")
    print(f"[INFO] calibration frames: {len(calibration_paths)}")
    print(f"[INFO] evaluation frames: {len(evaluation_paths)}")
    print(f"[INFO] loading model: {args.model}")

    model = YOLO(args.model)

    print("[INFO] calibration: collecting entry events...")
    entry_events, frame_w, frame_h = collect_entry_events(
        model=model,
        frame_paths=calibration_paths,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        edge_margin_frac=args.edge_margin_frac,
        save_dir=calib_vis_dir if args.save_visualizations else None,
    )
    print(f"[INFO] entry events found: {len(entry_events)}")

    patches = build_hotspots_from_events(
        events=entry_events,
        frame_w=frame_w,
        frame_h=frame_h,
        grid_cols=args.grid_cols,
        grid_rows=args.grid_rows,
        min_events_per_hotspot=args.min_events_per_hotspot,
        patch_expand_frac=args.patch_expand_frac,
    )
    print(f"[INFO] hotspot patches created: {len(patches)}")

    calib_summary = {
        "frames_dir": args.frames_dir,
        "model": args.model,
        "fps": args.fps,
        "frame_size": {"width": frame_w, "height": frame_h},
        "entry_events": [asdict(e) for e in entry_events],
        "patches": [asdict(p) for p in patches],
    }
    save_json(out_dir / "calibration_summary.json", calib_summary)

    if args.save_visualizations and patches:
        first_frame = read_image(calibration_paths[0])
        vis = draw_hotspots(first_frame, patches)
        cv2.imwrite(str(out_dir / "hotspots_overlay.jpg"), vis)

    print("[INFO] evaluation: collecting full-frame ground truth entry events...")
    model_eval_gt = YOLO(args.model)
    gt_events_per_patch = collect_eval_ground_truth(
        model=model_eval_gt,
        frame_paths=evaluation_paths,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        patches=patches,
        edge_margin_frac=args.edge_margin_frac,
        save_dir=eval_gt_vis_dir if args.save_visualizations else None,
    )

    print("[INFO] evaluation: simulating scheduled hotspot scanning...")
    model_eval_patch = YOLO(args.model)
    eval_results = evaluate_hit_rate(
        model=model_eval_patch,
        frame_paths=evaluation_paths,
        patches=patches,
        gt_events_per_patch=gt_events_per_patch,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        save_dir=eval_patch_vis_dir if args.save_visualizations else None,
    )
    save_json(out_dir / "evaluation_results.json", eval_results)

    print("\n=== SUMMARY ===")
    print(f"Hotspot patches: {len(patches)}")
    print(f"Overall GT new-object entries in hotspots: {eval_results['overall']['gt_total']}")
    print(f"Overall hits: {eval_results['overall']['hits']}")
    print(f"Overall misses: {eval_results['overall']['misses']}")
    print(f"Overall hit rate: {eval_results['overall']['hit_rate']:.3f}")

    print("\nPer patch:")
    for pid, info in eval_results["per_patch"].items():
        p = info["patch"]
        print(
            f"  patch {pid}: priority={p['priority']}, "
            f"every={p['scan_every_n_frames']}, "
            f"count={p['count']}, "
            f"gt={info['gt_total']}, hits={info['hits']}, "
            f"hit_rate={info['hit_rate']:.3f}"
        )


if __name__ == "__main__":
    main()

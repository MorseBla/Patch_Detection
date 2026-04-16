from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any


#outputs will be crops with priorities
#case study/test on where new objects appear

#test/impelemtnation
#first 10 seconds of video to extract edge crops and priorities
#do this by looking for new objects via full-frame detection, and recording their location, frequency, speed?
#remaining 20 to measure the hit rate of those crops running at their priorities


@dataclass
class Crop:
    """
    Represents a crop taken from the original frame.

    x, y = top-left corner in original image coordinates
    w, h = crop width and height
    deadline = scheduling deadline for this crop
    kind = distinguishes tracked-object crops vs search-for-new-object crops
    meta = optional room for dynamic scoring, source tags, etc.
    """
    x: int
    y: int
    w: int
    h: int
    deadline: float
    kind: str = "new_object_search"
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h


def _clamp_region(
    x: int,
    y: int,
    w: int,
    h: int,
    image_w: int,
    image_h: int,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Clamp a region to image bounds.
    Returns None if the clamped region becomes invalid.
    """
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image_w, x + w)
    y2 = min(image_h, y + h)

    clamped_w = x2 - x1
    clamped_h = y2 - y1

    if clamped_w <= 0 or clamped_h <= 0:
        return None

    return x1, y1, clamped_w, clamped_h


def _deduplicate_regions(
    regions: List[Crop],
) -> List[Crop]:
    """
    Remove exact duplicates.
    """
    seen = set()
    unique = []

    for r in regions:
        key = (r.x, r.y, r.w, r.h, r.deadline, r.kind)
        if key not in seen:
            seen.add(key)
            unique.append(r)

    return unique


def create_new_object_crops(
    image_shape: Tuple[int, int],
    *,
    deadline: float,
    edge_thickness_ratio: float = 0.15,
    corner_box_ratio: float = 0.20,
    add_center: bool = False,
    extra_regions: Optional[List[Tuple[int, int, int, int]]] = None,
    dynamic_region_generator=None,
) -> List[Crop]:
    """
    Create crops for scanning for *new* objects.

    Parameters
    ----------
    image_shape:
        (height, width) of the frame.
    deadline:
        Deadline assigned to each new-object search crop.
    edge_thickness_ratio:
        Thickness of top/bottom/left/right search bands as a fraction of image size.
    corner_box_ratio:
        Size of corner boxes as a fraction of image size.
    add_center:
        Whether to include a center search region.
    center_box_ratio:
        Size of center search box as a fraction of image size.
    extra_regions:
        Optional user-specified regions [(x, y, w, h), ...].
        Good place for offline-computed hotspots.
    dynamic_region_generator:
        Optional callable:
            dynamic_region_generator(image_h, image_w) -> List[(x, y, w, h)]
        Good hook for future dynamic hotspot logic.

    Returns
    -------
    List[Crop]
        Search crops for new-object detection.
    """
    image_h, image_w = image_shape

    if image_h <= 0 or image_w <= 0:
        raise ValueError("image_shape must contain positive dimensions")
    if not (0 < edge_thickness_ratio <= 1.0):
        raise ValueError("edge_thickness_ratio must be in (0, 1]")
    if not (0 < corner_box_ratio <= 1.0):
        raise ValueError("corner_box_ratio must be in (0, 1]")
    if add_center and not (0 < center_box_ratio <= 1.0):
        raise ValueError("center_box_ratio must be in (0, 1]")

    crops: List[Crop] = []

    # -------------------------
    # 1) Edge bands
    # -------------------------
    edge_h = max(1, int(round(image_h * edge_thickness_ratio)))
    edge_w = max(1, int(round(image_w * edge_thickness_ratio)))

    default_regions = [
        # top band
        (0, 0, image_w, edge_h, "top_edge"),
        # bottom band
        (0, image_h - edge_h, image_w, edge_h, "bottom_edge"),
        # left band
        (0, 0, edge_w, image_h, "left_edge"),
        # right band
        (image_w - edge_w, 0, edge_w, image_h, "right_edge"),
    ]

    # -------------------------
    # 2) Corner boxes
    # -------------------------
    corner_h = max(1, int(round(image_h * corner_box_ratio)))
    corner_w = max(1, int(round(image_w * corner_box_ratio)))

    default_regions.extend([
        (0, 0, corner_w, corner_h, "top_left_corner"),
        (image_w - corner_w, 0, corner_w, corner_h, "top_right_corner"),
        (0, image_h - corner_h, corner_w, corner_h, "bottom_left_corner"),
        (image_w - corner_w, image_h - corner_h, corner_w, corner_h, "bottom_right_corner"),
    ])

    # -------------------------
    # 4) Optional offline/manual hotspots
    # -------------------------
    if extra_regions:
        for x, y, w, h in extra_regions:
            clamped = _clamp_region(x, y, w, h, image_w, image_h)
            if clamped is None:
                continue
            cx, cy, cw, ch = clamped
            crops.append(
                Crop(
                    x=cx,
                    y=cy,
                    w=cw,
                    h=ch,
                    deadline=deadline,
                    kind="new_object_search",
                    meta={"source": "extra_region", "priority_hint": "manual_or_offline"},
                )
            )

    # -------------------------
    # 5) Optional dynamic hotspots
    # -------------------------
    if dynamic_region_generator is not None:
        dynamic_regions = dynamic_region_generator(image_h, image_w)
        for x, y, w, h in dynamic_regions:
            clamped = _clamp_region(x, y, w, h, image_w, image_h)
            if clamped is None:
                continue
            cx, cy, cw, ch = clamped
            crops.append(
                Crop(
                    x=cx,
                    y=cy,
                    w=cw,
                    h=ch,
                    deadline=deadline,
                    kind="new_object_search",
                    meta={"source": "dynamic_region", "priority_hint": "dynamic"},
                )
            )

    return _deduplicate_regions(crops)

crops = create_new_object_crops(
    image_shape=(1080, 1920),
    deadline=0.080,
    edge_thickness_ratio=0.12,
    corner_box_ratio=0.18,
    add_center=False,
    extra_regions=[(700, 200, 250, 180)],
)

for c in crops:
    print(c)

from dataclasses import dataclass, field
from typing import Any, List, Tuple
import time

@dataclass
class CropBox:
    x: int          # top-left x
    y: int          # top-left y
    w: int
    h: int
    id: Any = None

    @property
    def x1(self) -> int:
        return self.x

    @property
    def y1(self) -> int:
        return self.y

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h


@dataclass
class PatchGroup:
    x: int
    y: int
    w: int
    h: int
    members: List[Any] = field(default_factory=list)

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


def combine_crops_into_larger_patches(crops: List[CropBox]) -> List[PatchGroup]:
    """
    Greedily merges crop boxes when replacing them with one enclosing crop
    reduces total cropped area.

    Input:
        crops: list of CropBox(x, y, w, h, id)

    Output:
        list of PatchGroup(x, y, w, h, members)

    Merge rule:
        Merge two current groups if:
            area(enclosing_bbox(group1, group2)) < area(group1) + area(group2)

    Notes:
        - This is greedy, not globally optimal.
        - The returned patch is just one larger crop on the original image.
        - Touching boxes usually give equal area, not a strict reduction.
        - Strict pairwise improvement requires overlap area > 0.
    """
    if not crops:
        return []

    # Start with each crop as its own group
    groups = []
    for i, c in enumerate(crops):
        groups.append(
            PatchGroup(
                x=c.x,
                y=c.y,
                w=c.w,
                h=c.h,
                members=[c.id if c.id is not None else i],
            )
        )

    def enclosing_bbox(g1: PatchGroup, g2: PatchGroup) -> Tuple[int, int, int, int]:
        x1 = min(g1.x, g2.x)
        y1 = min(g1.y, g2.y)
        x2 = max(g1.x + g1.w, g2.x + g2.w)
        y2 = max(g1.y + g1.h, g2.y + g2.h)
        return x1, y1, x2, y2

    while True:
        best_i = -1
        best_j = -1
        best_new_group = None
        best_saving = 0

        # Find the best beneficial merge
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                x1, y1, x2, y2 = enclosing_bbox(groups[i], groups[j])
                merged_w = x2 - x1
                merged_h = y2 - y1
                merged_area = merged_w * merged_h

                old_area = groups[i].area + groups[j].area
                saving = old_area - merged_area

                if saving > best_saving:
                    best_saving = saving
                    best_i = i
                    best_j = j
                    best_new_group = PatchGroup(
                        x=x1,
                        y=y1,
                        w=merged_w,
                        h=merged_h,
                        members=groups[i].members + groups[j].members,
                    )

        # No beneficial merge left
        if best_saving <= 0:
            break

        # Apply best merge
        for idx in sorted((best_i, best_j), reverse=True):
            groups.pop(idx)
        groups.append(best_new_group)

    return groups


crops = [
    CropBox(x=100, y=100, w=40, h=40, id="A"),
    CropBox(x=120, y=110, w=50, h=35, id="B"),
    CropBox(x=400, y=400, w=30, h=30, id="C"),
]

start = time.perf_counter()
groups = combine_crops_into_larger_patches(crops)
end = time.perf_counter()

print(f"Elapsed time: {end-start:.6f} seconds")

for g in groups:
    print(
        f"patch: x={g.x}, y={g.y}, w={g.w}, h={g.h}, area={g.area}, members={g.members}"
    )

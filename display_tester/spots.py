"""Screen-off check: black spots on the unlit LCD glass.

With the display switched off the glass is an even grey.  A black spot (ink, dirt under the
polariser, a pressure mark, leaked liquid crystal) is a small blob clearly darker than the glass
around it.  Each blob is compared with a smooth estimate of the local glass level, so uneven
lighting across the glass does not matter; light scratches and reflections are brighter than
the glass and are ignored.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .grid import COLS
from .locate import WARP_H, WARP_W

# Nominal position of the 2 x 16 character cells on the straightened glass (measured on good
# photos): used only to say roughly where a spot is.
CELLS_X0, CELLS_X1 = 105.0, 1505.0
CELLS_Y0, CELLS_YMID, CELLS_Y1 = 40.0, 170.0, 305.0
EDGE_X, EDGE_Y = 0.02, 0.05      # ignore this share of the glass at each edge (bezel shadow)


@dataclass
class Spot:
    x: float          # centre in the straightened glass (1600 x 340)
    y: float
    area: int         # pixels in the straightened glass
    strength: float   # how much darker than the glass, 0..1
    where: str        # e.g. "row 2 col 5" or "left of row 1"

    def describe(self):
        return f"black spot {self.where} (size {self.area} px, {self.strength:.0%} darker than the glass)"


def _where(x, y):
    row = 1 if y < CELLS_YMID else 2
    if x < CELLS_X0:
        return f"left of row {row}"
    if x > CELLS_X1:
        return f"right of row {row}"
    if y < CELLS_Y0 or y > CELLS_Y1:
        side = "above" if y < CELLS_Y0 else "below"
        col = int(np.clip((x - CELLS_X0) / ((CELLS_X1 - CELLS_X0) / COLS), 0, COLS - 1)) + 1
        return f"{side} col {col}"
    col = int(np.clip((x - CELLS_X0) / ((CELLS_X1 - CELLS_X0) / COLS), 0, COLS - 1)) + 1
    return f"at row {row} col {col}"


def find_spots(warped, rel=0.15, min_diff=18.0, min_area=40):
    """Dark blobs on the straightened unlit glass. Returns (spots, glass_level)."""
    g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(g, 61).astype(np.float32)          # local glass level, spots removed
    gf = g.astype(np.float32)
    diff = bg - gf
    mask = ((diff > min_diff) & (diff / np.maximum(bg, 1.0) > rel)).astype(np.uint8)
    mx, my = int(EDGE_X * WARP_W), int(EDGE_Y * WARP_H)
    mask[:my], mask[-my:], mask[:, :mx], mask[:, -mx:] = 0, 0, 0, 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
    spots = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y = map(float, cents[i])
        strength = float((diff / np.maximum(bg, 1.0))[lab == i].max())
        spots.append(Spot(x, y, area, round(strength, 2), _where(x, y)))
    spots.sort(key=lambda s: -s.area)
    return spots, float(np.median(g))

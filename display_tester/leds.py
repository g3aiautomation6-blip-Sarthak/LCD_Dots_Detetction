"""Indicator LED state detection.

LED positions are stored in rectified-LCD coordinates (the LCD window is
1600 x 340), so they follow the board wherever it sits in the photo.
"""

from dataclasses import dataclass

import cv2
import numpy as np

ON, OFF, NOT_VISIBLE = "ON", "OFF", "NOT_VISIBLE"


@dataclass
class LedSpec:
    key: str
    name: str
    colour: str          # "red" | "green" | "any"
    x: float             # centre in rectified-LCD coordinates
    y: float
    radius: float        # in rectified-LCD units


@dataclass
class LedReading:
    key: str
    name: str
    state: str
    lit_fraction: float      # share of pixels in the LED disc that are near-saturated
    hue_ok: bool             # glow colour matches the spec (only meaningful when ON)
    centre: tuple            # source-image pixel centre
    radius: float            # source-image pixel radius


def _hue_matches(hsv_ring, colour):
    if colour == "any" or hsv_ring.size == 0:
        return True
    h, s, v = hsv_ring[:, 0], hsv_ring[:, 1], hsv_ring[:, 2]
    glow = (s > 80) & (v > 120)
    if glow.sum() < 10:
        return False
    hg = h[glow]
    if colour == "red":
        return float(((hg < 12) | (hg > 165)).mean()) > 0.5
    if colour == "green":
        return float(((hg > 25) & (hg < 95)).mean()) > 0.5
    return True


def is_greyscale(img):
    """True for a black & white camera image (all three channels the same)."""
    if img.ndim < 3 or img.shape[2] == 1:
        return True
    s = img[::7, ::7].astype(np.int16)
    return int(np.abs(s[..., 0] - s[..., 1]).max()) <= 4 and int(np.abs(s[..., 1] - s[..., 2]).max()) <= 4


# Black & white camera: no colour to check, and with the exposure turned down a lit
# LED is not saturated.  A pixel counts as lit when it is far brighter than the
# board around the LED.
GREY_MIN_LEVEL = 120        # never call anything darker than this lit
GREY_ABOVE_BOARD = 80       # lit pixel must be this much above the board (ring median)


def read_leds(img, window, specs, lit_threshold=0.30):
    if img.ndim < 3 or img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    grey = is_greyscale(img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]
    out = []
    for sp in specs:
        c = window.to_source([(sp.x, sp.y)])[0]
        edge = window.to_source([(sp.x + sp.radius, sp.y)])[0]
        r = float(np.linalg.norm(edge - c))
        x0, x1 = int(max(0, c[0] - 2 * r)), int(min(w, c[0] + 2 * r + 1))
        y0, y1 = int(max(0, c[1] - 2 * r)), int(min(h, c[1] + 2 * r + 1))
        if x1 <= x0 or y1 <= y0:
            out.append(LedReading(sp.key, sp.name, NOT_VISIBLE, 0.0, False, tuple(c), r))
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2
        disc = d2 < r * r
        ring = (d2 >= r * r) & (d2 < (1.8 * r) ** 2)
        if disc.sum() < 0.5 * np.pi * r * r:         # LED mostly outside the photo
            out.append(LedReading(sp.key, sp.name, NOT_VISIBLE, 0.0, False, tuple(c), r))
            continue
        patch = hsv[y0:y1, x0:x1]
        v = patch[..., 2]
        if grey:
            board = float(np.median(v[ring])) if ring.any() else 0.0
            level = max(GREY_MIN_LEVEL, board + GREY_ABOVE_BOARD)
            lit = float((v[disc] > level).mean())
        else:
            lit = float((v[disc] > 200).mean())
        state = ON if lit >= lit_threshold else OFF
        # a black & white camera cannot see colour: the LED is identified by position only
        hue_ok = True if grey or state != ON else _hue_matches(patch[ring], sp.colour)
        out.append(LedReading(sp.key, sp.name, state, lit, hue_ok, tuple(map(float, c)), r))
    return out

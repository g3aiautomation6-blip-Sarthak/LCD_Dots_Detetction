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
    colour: str = ""         # glow colour seen: "red" | "green" | "unclear"; "" = not checked


# OpenCV hue runs 0-180.  Red sits at both ends; the green LED shows from yellow-green
# (about 20 on a webcam) to green (about 40-60).  Orange (12-18) belongs to neither.
RED_HUE = (12, 160)          # red: below the first or above the second
GREEN_HUE = (18, 95)


def glow_colour(hsv_pixels):
    """Colour of the coloured glow around a lit LED: 'red', 'green' or 'unclear'."""
    if hsv_pixels.size == 0:
        return "unclear"
    h, s, v = hsv_pixels[:, 0], hsv_pixels[:, 1], hsv_pixels[:, 2]
    hg = h[(s > 80) & (v > 120)]
    if hg.size < 10:
        return "unclear"
    if float(((hg < RED_HUE[0]) | (hg > RED_HUE[1])).mean()) > 0.5:
        return "red"
    if float(((hg >= GREEN_HUE[0]) & (hg <= GREEN_HUE[1])).mean()) > 0.5:
        return "green"
    return "unclear"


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
        # a black & white camera cannot see colour (colour stays ""): the caller decides
        colour = "" if grey or state != ON else glow_colour(patch[disc | ring])
        hue_ok = sp.colour == "any" or colour in ("", sp.colour)
        out.append(LedReading(sp.key, sp.name, state, lit, hue_ok, tuple(map(float, c)), r, colour))
    return out

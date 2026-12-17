"""Locate the back-lit LCD window in a photo and rectify it to a fixed size."""

from dataclasses import dataclass

import cv2
import numpy as np

WARP_W, WARP_H = 1600, 340  # rectified LCD window size (aspect of the 1602 viewing area)


@dataclass
class LcdWindow:
    quad: np.ndarray        # 4x2 float32 corners in the source image (TL, TR, BR, BL)
    H: np.ndarray           # homography source -> rectified
    H_inv: np.ndarray       # homography rectified -> source
    warped: np.ndarray      # rectified BGR image (WARP_H x WARP_W)

    def to_source(self, pts):
        """Map rectified (x, y) points back to source-image pixels."""
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H_inv).reshape(-1, 2)


class LcdNotFound(RuntimeError):
    pass


class LcdCutOff(LcdNotFound):
    """The LCD runs off the edge of the photo: part of the display cannot be checked."""


def _order_corners(p):
    p = np.asarray(p, np.float32).reshape(-1, 2)
    s = p.sum(1)
    d = np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)


def locate_lcd(img):
    """Find the bright LCD window. Raises LcdNotFound if nothing plausible is found."""
    h, w = img.shape[:2]
    v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
    v = cv2.GaussianBlur(v, (5, 5), 0)
    otsu, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(5, int(min(h, w) * 0.015)) | 1
    m = 2

    def touches(c):
        x, y, bw, bh = cv2.boundingRect(c)
        return x <= m or y <= m or x + bw >= w - m or y + bh >= h - m

    # Otsu alone fails on dark photos (the LCD merges with the board and bezel) and on photos
    # with a bright wall behind the board (an LCD-shaped bright band at the photo edge).
    # Try several levels between Otsu and white; prefer a window that is fully inside the photo.
    best, best_score, best_edge = None, 0.0, True
    for t in sorted({int(otsu + (250 - otsu) * f) for f in (0.0, 0.2, 0.4, 0.6)}):
        mask = cv2.morphologyEx((v > t).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.02 * h * w:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            if min(rw, rh) == 0:
                continue
            aspect = max(rw, rh) / min(rw, rh)
            fill = area / (rw * rh)
            if not (3.0 <= aspect <= 6.5) or fill < 0.85:
                continue
            edge = touches(c)
            score = area * fill
            if (best_edge and not edge) or (edge == best_edge and score > best_score):
                best, best_score, best_edge = c, score, edge
    if best is None:
        raise LcdNotFound("no back-lit 16x2 LCD window found in image")
    touches_edge = best_edge
    # A whole LCD glass is ~4.7-4.9 : 1.  Touching the photo edge only matters when the box is
    # clearly shorter than that (part of the window is missing); a glass margin that just
    # reaches the edge, with every character box still in view, is fine.
    (_, _), (rw, rh), _ = cv2.minAreaRect(best)
    if touches_edge and max(rw, rh) / min(rw, rh) < 4.5:
        raise LcdCutOff("LCD is cut off at the edge of the photo: move the camera so the whole LCD is in view")
    return _window(img, best)


def _window(img, contour):
    """Straighten the quadrilateral around `contour` to WARP_W x WARP_H."""
    hull = cv2.convexHull(contour)
    quad = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(quad) != 4:
        quad = cv2.boxPoints(cv2.minAreaRect(contour))
    quad = _order_corners(quad)
    dst = np.float32([[0, 0], [WARP_W, 0], [WARP_W, WARP_H], [0, WARP_H]])
    H = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(img, H, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR)
    return LcdWindow(quad=quad, H=H, H_inv=np.linalg.inv(H), warped=warped)


def locate_unlit_lcd(img):
    """Find the LCD glass with the backlight OFF: a grey LCD-shaped rectangle framed by the black
    bezel.  It is the hole inside the dark bezel region, so the bright board around it does
    not matter.  Raises LcdNotFound if nothing plausible is found."""
    h, w = img.shape[:2]
    v = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2], (5, 5), 0)
    otsu, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best, best_area = None, 0.0
    for t in (otsu * 0.5, otsu * 0.7, otsu):
        dark = (v < t).astype(np.uint8) * 255
        contours, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        for c, hh in zip(contours, hier[0]):
            if hh[3] < 0:                      # only holes inside a dark region
                continue
            area = cv2.contourArea(c)
            if area < 0.05 * h * w:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            if min(rw, rh) == 0:
                continue
            aspect, fill = max(rw, rh) / min(rw, rh), area / (rw * rh)
            if 3.0 <= aspect <= 6.5 and fill >= 0.85 and area > best_area:
                best, best_area = c, area
    if best is None:
        raise LcdNotFound("no LCD glass found inside the black bezel")
    return _window(img, best)


def contrast_map(warped):
    """Per-pixel 'darkness' relative to local backlight level, 0 (background) .. ~0.5 (lit dot)."""
    g = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.dilate(g, np.ones((161, 161), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), 25)
    return np.clip((bg - g) / np.maximum(bg, 1.0), 0.0, 1.0)

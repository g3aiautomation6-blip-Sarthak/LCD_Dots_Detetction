"""Decode every character cell of the LCD dot-by-dot."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import font
from .grid import CELL_H, CELL_W, COLS, DOTS_X, DOTS_Y, ROWS, Lattice

MAX_GLYPH_DISTANCE = 4     # more dots wrong than this -> character reported as '?'
MIN_LIT_AMPLITUDE = 0.08   # a dot must be at least this much darker than its cell's gaps
ALL_ON_FRACTION = 0.40     # cell counts as fully lit if its dimmest dot exceeds this x its 95th pct


@dataclass
class Cell:
    row: int
    col: int
    char: str
    distance: int            # dots that differ from the matched glyph
    bits: np.ndarray         # 8x5 measured on/off
    levels: np.ndarray       # 8x5 contrast above the cell's own background
    threshold: float


@dataclass
class LcdReading:
    cells: list = field(default_factory=list)   # ROWS*COLS Cell objects, row-major
    amplitude: float = 0.0                       # typical lit-dot contrast

    @property
    def lines(self):
        return ["".join(self.cell(r, c).char for c in range(COLS)) for r in range(ROWS)]

    def cell(self, row, col):
        return self.cells[row * COLS + col]

    @property
    def lit_dots(self):
        return int(sum(c.bits.sum() for c in self.cells))


def _sample(R, pts):
    xi = np.clip(np.rint(pts[..., 0]).astype(int), 0, R.shape[1] - 1)
    yi = np.clip(np.rint(pts[..., 1]).astype(int), 0, R.shape[0] - 1)
    return R[yi, xi]


def _cell_threshold(lv, hi):
    """On/off threshold for one cell.

    * nothing clearly darker than the gaps -> blank cell
    * every dot well above the background  -> all lit (pixel test); the backlight
      gradient inside such a cell must not split it into two classes
    * otherwise Otsu on the cell's own 40 levels, clamped to a sane band
    """
    if hi < MIN_LIT_AMPLITUDE:
        return np.inf
    if lv.min() > ALL_ON_FRACTION * hi:
        return -np.inf
    v = np.sort(lv.ravel())
    best_t, best_var = 0.5 * hi, -1.0
    for k in range(1, len(v)):
        a, b = v[:k], v[k:]
        var = len(a) * len(b) * (b.mean() - a.mean()) ** 2
        if var > best_var:
            best_var, best_t = var, 0.5 * (v[k - 1] + v[k])
    return float(np.clip(best_t, max(MIN_LIT_AMPLITUDE, 0.25 * hi), 0.6 * hi))


def _cell_ring(lattice, r, c):
    """Gap sample points around one cell: left/right columns (8 each, one per dot
    row) and top/bottom rows (5 each, one per dot column), in rectified pixels."""
    gx = CELL_W + (1 - CELL_W) / 2
    gy = CELL_H + (1 - CELL_H) / 2
    jy = r + (np.arange(DOTS_Y) + 0.5) / DOTS_Y * CELL_H
    ix = c + (np.arange(DOTS_X) + 0.5) / DOTS_X * CELL_W
    parts = {
        "left": (np.full(DOTS_Y, c - 1 + gx), jy),
        "right": (np.full(DOTS_Y, c + gx), jy),
        "top": (ix, np.full(DOTS_X, r - 1 + gy)),
        "bottom": (ix, np.full(DOTS_X, r + gy)),
    }
    out = {}
    for k, (X, Y) in parts.items():
        px, py = lattice.map(X, Y, row=r)
        pts = np.stack([px, py], -1)
        if lattice.offsets is not None:
            pts = pts + lattice.offsets[r, c]
        out[k] = pts
    return out


def read_lcd(warped, lattice: Lattice):
    """Decode all cells from the rectified LCD image."""
    dx, dy = lattice.dot_pitch
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # small blur for the dots; the gap samples are averaged over a wider area
    g_dot = cv2.GaussianBlur(gray, (0, 0), max(0.8, 0.18 * min(dx, dy)))
    g_gap = cv2.GaussianBlur(gray, (0, 0), max(1.0, 0.25 * min(dx, dy)))
    centres = lattice.dot_centres()                     # (ROWS, COLS, 8, 5, 2)
    fx = (np.arange(DOTS_X) + 0.5) / DOTS_X             # horizontal position inside cell
    fy = (np.arange(DOTS_Y) + 0.5) / DOTS_Y

    # contrast of every dot against the backlight interpolated from the gaps on all
    # four sides of its cell (gaps are never lit, so they show the true local background)
    levels = np.zeros((ROWS, COLS, DOTS_Y, DOTS_X), np.float32)
    for r in range(ROWS):
        for c in range(COLS):
            ring = {k: _sample(g_gap, v) for k, v in _cell_ring(lattice, r, c).items()}
            bg_h = ring["left"][:, None] * (1 - fx)[None, :] + ring["right"][:, None] * fx[None, :]
            bg_v = ring["top"][None, :] * (1 - fy)[:, None] + ring["bottom"][None, :] * fy[:, None]
            bg = 0.5 * (bg_h + bg_v)
            levels[r, c] = (bg - _sample(g_dot, centres[r, c])) / np.maximum(bg, 1.0)

    cell_hi = np.percentile(levels.reshape(ROWS, COLS, -1), 95, axis=2)       # (ROWS, COLS)
    lit_cells = cell_hi[cell_hi > MIN_LIT_AMPLITUDE]
    reading = LcdReading(amplitude=float(np.median(lit_cells)) if lit_cells.size else 0.0)

    for r in range(ROWS):
        for c in range(COLS):
            lv = levels[r, c]
            thr = _cell_threshold(lv, float(cell_hi[r, c]))
            bits = (lv > thr).astype(np.uint8)
            ch, dist, _ = font.match(bits)
            if dist > MAX_GLYPH_DISTANCE:
                ch = "?"
            reading.cells.append(Cell(r, c, ch, dist, bits, lv, thr))
    return reading

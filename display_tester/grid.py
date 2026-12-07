"""Fit the 16x2 HD44780 dot lattice to the rectified LCD image.

Lattice model (in 'pitch units'): column c in 0..15, row r in 0..1, each cell is
5x8 dots.  Dot (i, j) of cell (c, r) sits at
    X = c + (i + 0.5) / 5 * CELL_W         Y = r + (j + 0.5) / 8 * CELL_H
and is mapped to rectified pixels by an affine transform
    px = x0 + a*X + c_*Y        py = y0 + b*X + d*Y
The fit maximises contrast on dot centres while penalising contrast in the
gaps between cells, where a correctly aligned lattice never has lit pixels.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from .locate import WARP_W, WARP_H

COLS, ROWS = 16, 2
DOTS_X, DOTS_Y = 5, 8
CELL_W = 0.83   # cell width as a fraction of the character pitch (2.95 / 3.55 mm)
CELL_H = 0.88   # cell height as a fraction of the row pitch

# Prior position of the lattice inside the rectified window, as fractions of the
# window, measured from the all-pixels test images.
PRIOR = dict(x0=106 / 1600, y0=38 / 340, a=86.6 / 1600, d=151 / 340)


@dataclass
class Lattice:
    """Global affine lattice plus a per-row affine correction and per-cell offsets."""
    x0: float
    y0: float
    a: float
    b: float
    c: float
    d: float
    score: float = 0.0
    rows: np.ndarray = None      # (ROWS, 6) per-row affine params [x0, y0, a, b, c, d]
    offsets: np.ndarray = None   # (ROWS, COLS, 2) per-cell pixel offsets

    @property
    def params(self):
        return np.array([self.x0, self.y0, self.a, self.b, self.c, self.d], np.float32)

    def _row_params(self, r):
        return self.rows[r] if self.rows is not None else self.params

    def map(self, X, Y, row=None):
        X = np.asarray(X, np.float32)
        Y = np.asarray(Y, np.float32)
        p = self._row_params(row) if row is not None else self.params
        x0, y0, a, b, c, d = p[:6]
        px, py = x0 + a * X + c * Y, y0 + b * X + d * Y
        if len(p) > 6:                       # lens bend along the row
            q = _bend(X)
            px, py = px + p[6] * q, py + p[7] * q
        return px, py

    def dot_centres(self):
        """Array (ROWS, COLS, DOTS_Y, DOTS_X, 2) of rectified pixel coordinates."""
        X, Y = _dot_units()
        out = np.zeros(X.shape + (2,), np.float32)
        for r in range(ROWS):
            px, py = self.map(X[r], Y[r], row=r)
            out[r, ..., 0], out[r, ..., 1] = px, py
            if self.offsets is not None:
                out[r] += self.offsets[r][:, None, None, :]
        return out

    def cell_quad(self, col, row):
        X = np.array([col, col + CELL_W, col + CELL_W, col], np.float32)
        Y = np.array([row, row, row + CELL_H, row + CELL_H], np.float32)
        px, py = self.map(X, Y, row=row)
        q = np.stack([px, py], -1)
        if self.offsets is not None:
            q = q + self.offsets[row, col]
        return q

    def gap_points(self, col, row):
        """Rectified pixel coordinates of the dark gap samples around one cell."""
        _, _, GX, GY = _units(rows=[row], cols=[col])
        px, py = self.map(GX, GY, row=row)
        pts = np.stack([px, py], -1)
        if self.offsets is not None:
            pts = pts + self.offsets[row, col]
        return pts

    @property
    def dot_pitch(self):
        return abs(self.a) * CELL_W / DOTS_X, abs(self.d) * CELL_H / DOTS_Y


def _bend(X):
    """Bend profile along a row: 0 in the middle, 1 at both ends (in pixels per unit
    of the bend parameters).  Models lens barrel / pincushion distortion that a
    flat perspective warp cannot remove."""
    return ((np.asarray(X, np.float32) - COLS / 2) / (COLS / 2)) ** 2


def _dot_units():
    r, c, j, i = np.meshgrid(np.arange(ROWS), np.arange(COLS), np.arange(DOTS_Y), np.arange(DOTS_X), indexing="ij")
    X = c + (i + 0.5) / DOTS_X * CELL_W
    Y = r + (j + 0.5) / DOTS_Y * CELL_H
    return X.astype(np.float32), Y.astype(np.float32)


def _gap_units(rows=range(ROWS), cols=range(COLS)):
    """Sample points in the dark gaps around the given cells (unit coordinates)."""
    xs, ys = [], []
    gx = CELL_W + (1 - CELL_W) / 2          # centre of the gap right of a cell
    gy = CELL_H + (1 - CELL_H) / 2          # centre of the gap below a cell
    cols = list(cols)
    for r in rows:
        for c in [cols[0] - 1] + cols:      # vertical gaps, including the left margin
            for j in range(DOTS_Y):
                xs.append(c + gx)
                ys.append(r + (j + 0.5) / DOTS_Y * CELL_H)
        for rr in (r - 1, r):               # horizontal gaps above and below the row
            for c in cols:
                for i in range(DOTS_X):
                    xs.append(c + (i + 0.5) / DOTS_X * CELL_W)
                    ys.append(rr + gy)
    return np.array(xs, np.float32), np.array(ys, np.float32)


def _units(rows=range(ROWS), cols=range(COLS)):
    X, Y = _dot_units()
    X = X[list(rows)][:, list(cols)].ravel()
    Y = Y[list(rows)][:, list(cols)].ravel()
    return (X, Y) + _gap_units(rows, cols)


def _sample(Rb, px, py):
    xi = np.clip(np.rint(px).astype(np.int32), 0, Rb.shape[1] - 1)
    yi = np.clip(np.rint(py).astype(np.int32), 0, Rb.shape[0] - 1)
    return Rb[yi, xi]


def _score_batch(Rb, P, units, off=None):
    """P: (N, 6) affine params [x0, y0, a, b, c, d]; off: optional (N, 2) pixel shift."""
    DX, DY, GX, GY = units
    x0, y0, a, b, c, d = (P[:, k:k + 1] for k in range(6))
    if off is not None:
        x0 = x0 + off[:, :1]
        y0 = y0 + off[:, 1:]
    dpx, dpy = x0 + a * DX + c * DY, y0 + b * DX + d * DY
    gpx, gpy = x0 + a * GX + c * GY, y0 + b * GX + d * GY
    if P.shape[1] > 6:                        # lens bend along the row
        bx, by = P[:, 6:7], P[:, 7:8]
        qd, qg = _bend(DX), _bend(GX)
        dpx, dpy = dpx + bx * qd, dpy + by * qd
        gpx, gpy = gpx + bx * qg, gpy + by * qg
    dots = _sample(Rb, dpx, dpy)
    gaps = _sample(Rb, gpx, gpy)
    # the brightest dots reward aligning lit dots; the gaps must stay dark
    k = max(1, dots.shape[1] // 8)
    top = np.partition(dots, dots.shape[1] - k, axis=1)[:, -k:].mean(1)
    return top + 0.5 * dots.mean(1) - 2.0 * gaps.mean(1)


def _refine(Rb, p, units, steps, rounds=4):
    """Greedy coordinate ascent with shrinking steps."""
    p = np.asarray(p, np.float32)
    sc = float(_score_batch(Rb, p[None], units)[0])
    steps = np.asarray(steps, np.float32).copy()
    for _ in range(rounds):
        improved = True
        while improved:
            improved = False
            cand = []
            for k in range(len(p)):
                if steps[k] == 0:
                    continue
                for sgn in (-1, 1):
                    q = p.copy()
                    q[k] += sgn * steps[k]
                    cand.append(q)
            cand = np.array(cand)
            s2 = _score_batch(Rb, cand, units)
            i = int(np.argmax(s2))
            if s2[i] > sc + 1e-6:
                p, sc, improved = cand[i], float(s2[i]), True
        steps *= 0.5
    return p, sc


def fit_lattice(R):
    """Fit the lattice to contrast map R (from locate.contrast_map)."""
    dot_px = PRIOR["a"] * WARP_W * CELL_W / DOTS_X
    Rb = cv2.GaussianBlur(R, (0, 0), dot_px * 0.25)
    base = np.array([PRIOR["x0"] * WARP_W, PRIOR["y0"] * WARP_H, PRIOR["a"] * WARP_W, 0.0, 0.0,
                     PRIOR["d"] * WARP_H], np.float32)
    all_units = _units()

    # 1) coarse exhaustive search over translation, scale and slant (kept below half a
    #    cell so the column index can never slip by one whole character)
    best = None
    tx, ty = np.meshgrid(np.arange(-36, 37, 3), np.arange(-24, 25, 3))
    for s in np.linspace(0.94, 1.06, 7):
        for sy in np.linspace(0.94, 1.06, 5):
            for b in np.linspace(-4, 4, 5):
                P = np.tile(base, (tx.size, 1))
                P[:, 0] += tx.ravel()
                P[:, 1] += ty.ravel()
                P[:, 2] *= s
                P[:, 3] = b
                P[:, 5] *= sy
                sc = _score_batch(Rb, P, all_units)
                i = int(np.argmax(sc))
                if best is None or sc[i] > best[1]:
                    best = (P[i].copy(), float(sc[i]))

    # 2) global refinement
    p, sc = _refine(Rb, best[0], all_units, [2.0, 2.0, 0.6, 0.5, 1.0, 1.0])

    # 3) per-row refinement: residual perspective makes the two rows slightly
    #    non-parallel after rectification
    #    and the lens bends it (row ends sit off a straight line): fit translation,
    #    scale and a bend for the whole row at once, so the gaps between all 16
    #    cells hold the row in place and it can never creep by a dot
    rows = np.zeros((ROWS, 8), np.float32)
    ox, oy = np.meshgrid(np.arange(-12, 13, 2), np.arange(-12, 13, 2))
    off = np.stack([ox.ravel(), oy.ravel()], 1).astype(np.float32)
    for r in range(ROWS):
        u = _units(rows=[r])
        best_r = None
        for bx in np.arange(-15, 15.1, 3):
            P = np.tile(np.r_[p, bx, 0.0].astype(np.float32), (len(off), 1))
            s_ = _score_batch(Rb, P, u, off)
            i = int(np.argmax(s_))
            if best_r is None or s_[i] > best_r[1]:
                q = P[i].copy()
                q[:2] += off[i]
                best_r = (q, float(s_[i]))
        rows[r], _ = _refine(Rb, best_r[0], u, [1.0, 1.0, 0.3, 0.3, 0.0, 0.5, 1.0, 1.0])

    lat = Lattice(*map(float, p), score=sc, rows=rows)

    # 4) per-cell offset (sub-dot), only where the cell has lit content; the rest
    #    follow a robust linear trend of their row
    lat.offsets = _cell_offsets(Rb, lat)
    return lat


def _robust_trend(g, v, lim, n=COLS):
    """Robust per-row trend of cell offsets v (k, 2) measured at columns g.
    Quadratic when enough cells (follows lens barrel / pincushion distortion),
    linear otherwise.  Returns (trend (n, 2), keep mask)."""
    g = np.asarray(g, np.float32)
    v = np.asarray(v, np.float32)
    deg = 2 if len(g) >= 6 else 1
    keep = np.ones(len(g), bool)
    for _ in range(3):
        coef = [np.polyfit(g[keep], v[keep, q], deg) for q in range(2)]
        pred = np.stack([np.polyval(coef[q], g) for q in range(2)], 1)
        new_keep = np.abs(v - pred).max(1) < lim
        if new_keep.sum() < deg + 2:
            break
        keep = new_keep
    trend = np.stack([np.polyval(coef[q], np.arange(n)) for q in range(2)], 1)
    return trend.astype(np.float32), keep


def _cell_offsets(Rb, lat, iterations=1):
    """Per-cell sub-dot offsets.  Each pass searches +-0.45 dot around the current
    estimate, then re-centres on a smooth (quadratic) trend of the row, so the
    offsets can follow lens distortion further than half a dot without any single
    cell being allowed to jump a whole dot on its own."""
    dxp, dyp = lat.dot_pitch
    lim_x, lim_y = 0.45 * dxp, 0.45 * dyp
    ox, oy = np.meshgrid(np.linspace(-lim_x, lim_x, 9), np.linspace(-lim_y, lim_y, 9))
    off = np.stack([ox.ravel(), oy.ravel()], 1).astype(np.float32)
    centre = np.zeros((ROWS, COLS, 2), np.float32)
    offsets = np.zeros((ROWS, COLS, 2), np.float32)
    for it in range(iterations):
        for r in range(ROWS):
            P = np.tile(lat.rows[r], (len(off), 1))
            good, vals = [], []
            for c in range(COLS):
                u = _units(rows=[r], cols=[c])
                s_ = _score_batch(Rb, P, u, off + centre[r, c])
                base = s_[len(off) // 2]
                px, py = lat.map(u[0], u[1], row=r)
                dots = _sample(Rb, px + centre[r, c, 0], py + centre[r, c, 1])
                if dots.max() > 0.15 and s_.max() > base + 0.01:   # cell has content
                    good.append(c)
                    vals.append(centre[r, c] + off[int(np.argmax(s_))])
            if len(good) >= 3:
                trend, keep = _robust_trend(good, vals, 0.35 * max(dxp, dyp))
                row = trend.copy()
                for gi, c in enumerate(good):
                    if keep[gi]:
                        row[c] = vals[gi]
                offsets[r] = row
                centre[r] = trend
            else:
                offsets[r] = centre[r]
        # stop once the trend no longer needs to move
        if it and np.abs(offsets - centre).max() < 0.25 * max(dxp, dyp):
            break
    return offsets


def _project(P, X, Y):
    """Row params P (N, 8) applied to unit points X, Y (M,) -> px, py (N, M)."""
    x0, y0, a, b, c, d, bx, by = (P[:, k:k + 1] for k in range(8))
    q = _bend(X)
    return x0 + a * X + c * Y + bx * q, y0 + b * X + d * Y + by * q


def fit_rows_to_template(R, lat, T):
    """Once the screen is known, re-fit each row as a whole (position, character
    pitch and lens bend) so its expected-lit dots sit on dark pixels and its
    expected-dark dots and the gaps on bright ones.  This fixes rows whose blind
    fit drifted where the row is mostly blank (nothing there to hold the pitch).
    Only whole-row parameters move, so no single dot or cell can be fitted away."""
    dxp, dyp = lat.dot_pitch
    Rs = cv2.GaussianBlur(R, (0, 0), max(1.0, 0.15 * min(dxp, dyp)))
    X, Y = _dot_units()
    for r in range(ROWS):
        t = T[r].ravel()
        if t.sum() < 10:
            continue
        GX, GY = _gap_units(rows=[r])
        onX, onY = X[r].ravel()[t], Y[r].ravel()[t]
        offX = np.r_[X[r].ravel()[~t], GX]
        offY = np.r_[Y[r].ravel()[~t], GY]

        def score(P):
            px, py = _project(P, onX, onY)
            s_on = _sample(Rs, px, py).mean(1)
            px, py = _project(P, offX, offY)
            return s_on - _sample(Rs, px, py).mean(1)

        base = np.asarray(lat.rows[r], np.float32)
        current = score(base[None])[0]
        if lat.offsets is not None and np.abs(lat.offsets[r]).max() > 0:
            # the current fit includes per-cell offsets: score it as it is
            C = lat.dot_centres()[r]
            gp = np.concatenate([lat.gap_points(c, r) for c in range(COLS)])
            s_on = _sample(Rs, C[..., 0].ravel()[t], C[..., 1].ravel()[t]).mean()
            offp = np.concatenate([C.reshape(-1, 2)[~t], gp])
            current = max(current, s_on - _sample(Rs, offp[:, 0], offp[:, 1]).mean())

        # coarse search: shift up to 1.2 dots, pitch +-3 %, bend
        tx = np.arange(-1.2, 1.21, 0.2) * dxp
        ty = np.arange(-0.6, 0.61, 0.3) * dyp
        sc = np.linspace(0.97, 1.03, 7)
        bx = np.arange(-15, 15.1, 3)
        g = np.stack(np.meshgrid(tx, ty, sc, bx, indexing="ij"), -1).reshape(-1, 4)
        P = np.tile(base, (len(g), 1))
        a_new = base[2] * g[:, 2]
        P[:, 0] = base[0] + g[:, 0] + (base[2] - a_new) * COLS / 2   # scale about the row centre
        P[:, 1] = base[1] + g[:, 1]
        P[:, 2] = a_new
        P[:, 6] = g[:, 3]
        s_ = np.concatenate([score(P[i:i + 2000]) for i in range(0, len(P), 2000)])
        p = P[int(np.argmax(s_))].copy()
        best = float(s_.max())
        # local refinement
        steps = np.array([1.0, 1.0, 0.3, 0.2, 0.0, 0.5, 1.0, 1.0], np.float32)
        for _ in range(4):
            improved = True
            while improved:
                improved = False
                cand = []
                for k in range(8):
                    if steps[k]:
                        for sgn in (-1, 1):
                            q = p.copy()
                            q[k] += sgn * steps[k]
                            cand.append(q)
                cand = np.array(cand, np.float32)
                s2 = score(cand)
                i = int(np.argmax(s2))
                if s2[i] > best + 1e-6:
                    p, best, improved = cand[i], float(s2[i]), True
            steps *= 0.5
        if best > current + 0.005:
            lat.rows[r] = p
            if lat.offsets is not None:
                lat.offsets[r] = 0
    return lat


def refine_with_template(R, lat, T, robust_px=None):
    """Second pass once the expected screen is known: shift each cell (up to half a
    dot) so that its expected-lit dots sit on dark pixels and its expected-dark dots
    and surrounding gaps sit on bright ones.  T: (ROWS, COLS, 8, 5) bool template.
    A half-dot shift cannot turn one glyph into another, so this only tightens the
    alignment; cells without content follow the robust trend of their row."""
    dxp, dyp = lat.dot_pitch
    Rs = cv2.GaussianBlur(R, (0, 0), max(1.0, 0.1 * min(dxp, dyp)))
    ox, oy = np.meshgrid(np.arange(-0.5 * dxp, 0.5 * dxp + 0.01, 1.0),
                         np.arange(-0.5 * dyp, 0.5 * dyp + 0.01, 1.0))
    off = np.stack([ox.ravel(), oy.ravel()], 1).astype(np.float32)
    C = lat.dot_centres()
    new = lat.offsets.copy() if lat.offsets is not None else np.zeros((ROWS, COLS, 2), np.float32)
    for r in range(ROWS):
        good, vals = [], []
        for c in range(COLS):
            t = T[r, c]
            if t.sum() < 3 or (~t).sum() == 0:
                continue
            gaps = lat.gap_points(c, r)
            on = C[r, c][t]
            offp = np.concatenate([C[r, c][~t], gaps])
            s_on = _sample(Rs, on[None, :, 0] + off[:, :1], on[None, :, 1] + off[:, 1:]).mean(1)
            s_off = _sample(Rs, offp[None, :, 0] + off[:, :1], offp[None, :, 1] + off[:, 1:]).mean(1)
            sc = s_on - s_off
            k = int(np.argmax(sc))
            if sc[k] <= 0.02:
                continue
            good.append(c)
            vals.append(new[r, c] + off[k])
        lim = robust_px or 0.35 * max(dxp, dyp)
        if len(good) >= 3:
            trend, keep = _robust_trend(good, vals, lim)
            v = np.array(vals, np.float32)
            row = trend.copy()
            for gi, c in enumerate(good):
                if keep[gi]:
                    row[c] = v[gi]
            new[r] = row
        elif good:
            for c, v in zip(good, vals):
                new[r, c] = v
    lat.offsets = new.astype(np.float32)
    return lat

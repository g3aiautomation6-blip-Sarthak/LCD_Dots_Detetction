#!/usr/bin/env python3
"""
16x2 character LCD inspection  (board CREST-03-OPT3-DISP-SC02C)

Four screens are checked, in this order:
  1. dots  - every one of the 16x2 cells shows a full 5x8 block; every dot must glow
  2. alnum - "ABCDEFGHIJKLMNOP" / "0123456780912345"
  3. keys  - "PRESS KEY1 :" / "PRESS KEY2 :"
  4. leds  - "ERROR LED :" / "GRID LED  :"  (+ optional check that the red/green status LEDs glow)

How it works
  - finds the backlit glass (largest bright region) and warps it flat  -> fixed ROI
  - fits the 16x2 cell / 5x8 dot grid to the expected screen, then refines each cell
    (shift + scale) to absorb lens distortion and camera tilt
  - measures every dot's contrast against a background plane fitted on the gaps
    around its cell (so glare and uneven backlight do not cause false fails)
  - compares each dot with what the screen should show:
        missing dot  (should glow, < MISSING of expected contrast) -> red X
        weak dot     (half glowing, < WEAK of expected contrast)   -> orange X
        extra dot    (should be off but glows > EXTRA)             -> magenta box
    any of these fails the image; the failing cell gets a red box with the reason.

Usage
  python lcd_inspect.py --seq dots.jpg alnum.jpg keys.jpg leds.jpg      # the 4-image sequence
  python lcd_inspect.py --type alnum img.jpg                           # one image, known screen
  python lcd_inspect.py --auto *.jpg                                   # detect the screen type per image
  options: --out results_dir
Outputs per image: <name>_result.jpg (annotated) + results.json + results.csv in --out.
"""
import argparse, csv, json, os, sys
import cv2
import numpy as np
from scipy.optimize import minimize

# ----------------------------------------------------------------------------- CONFIG
BLOCK = "\x7f" * 16                      # full 5x8 block in every cell
SCREENS = {
    "dots":  [BLOCK, BLOCK],
    "alnum": ["ABCDEFGHIJKLMNOP", "0123456780912345"],   # line 2 as the current firmware writes it
    "keys":  ["PRESS KEY1 :", "PRESS KEY2 :"],
    "leds":  ["ERROR LED :", "GRID LED  :"],
}
SEQ_ORDER = ["dots", "alnum", "keys", "leds"]
MISSING = 0.30          # lit dot below 30 % of expected contrast  -> not glowing
WEAK = 0.50             # lit dot below 50 %                         -> half glowing
EXTRA = 0.40            # dot that should be off but above 40 %      -> wrongly lit
CONTRAST_MIN = 0.08     # median lit-dot contrast for the whole screen (brightness/contrast check)
BACKLIGHT_MIN = 100     # median grey level of the glass (backlight check)
FIT_MIN = 0.05          # alignment score below this -> expected screen not found
LED_CHECK = {"leds": True}   # also require red DC-BUS and green +5V LEDs to glow on the leds screen
LED_MIN_PIXELS = {"red": 800, "green": 300}
WARP_W, WARP_H = 1600, 340
# initial grid in the warped crop: x0,y0 (first dot centre), cell pitch, dot pitch x, row pitch, dot pitch y, shear, rot
P0 = np.array([119.3, 46.3, 87.25, 14.6, 150.0, 16.5, 0.0, 0.0])

# HD44780 5x8 ROM font (only the characters used by the test screens)
FONT = {
    'A': "01110 10001 10001 10001 11111 10001 10001", 'B': "11110 10001 10001 11110 10001 10001 11110",
    'C': "01110 10001 10000 10000 10000 10001 01110", 'D': "11100 10010 10001 10001 10001 10010 11100",
    'E': "11111 10000 10000 11110 10000 10000 11111", 'F': "11111 10000 10000 11110 10000 10000 10000",
    'G': "01110 10001 10000 10111 10001 10001 01111", 'H': "10001 10001 10001 11111 10001 10001 10001",
    'I': "01110 00100 00100 00100 00100 00100 01110", 'J': "00111 00010 00010 00010 00010 10010 01100",
    'K': "10001 10010 10100 11000 10100 10010 10001", 'L': "10000 10000 10000 10000 10000 10000 11111",
    'M': "10001 11011 10101 10101 10001 10001 10001", 'N': "10001 10001 11001 10101 10011 10001 10001",
    'O': "01110 10001 10001 10001 10001 10001 01110", 'P': "11110 10001 10001 11110 10000 10000 10000",
    'R': "11110 10001 10001 11110 10100 10010 10001", 'S': "01111 10000 10000 01110 00001 00001 11110",
    'Y': "10001 10001 10001 01010 00100 00100 00100",
    '0': "01110 10001 10011 10101 11001 10001 01110", '1': "00100 01100 00100 00100 00100 00100 01110",
    '2': "01110 10001 00001 00010 00100 01000 11111", '3': "11111 00010 00100 00010 00001 10001 01110",
    '4': "00010 00110 01010 10010 11111 00010 00010", '5': "11111 10000 11110 00001 00001 10001 01110",
    '6': "00110 01000 10000 11110 10001 10001 01110", '7': "11111 00001 00010 00100 01000 01000 01000",
    '8': "01110 10001 10001 01110 10001 10001 01110", '9': "01110 10001 10001 01111 00001 00010 01100",
    ':': "00000 01100 01100 00000 01100 01100 00000", ' ': "00000 00000 00000 00000 00000 00000 00000",
    '\x7f': "11111 11111 11111 11111 11111 11111 11111 11111",
}


def glyph(ch):
    g = np.array([[int(b) for b in row] for row in FONT[ch].split()], bool)
    return np.vstack([g, np.zeros((1, 5), bool)]) if g.shape[0] == 7 else g


def template(lines):
    T = np.zeros((2, 16, 8, 5), bool)
    for r, line in enumerate(lines):
        for c, ch in enumerate(line.ljust(16)[:16]):
            T[r, c] = glyph(ch)
    return T


# ----------------------------------------------------------------------------- ROI
def find_lcd(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if cv2.contourArea(c) < 0.03 * img.shape[0] * img.shape[1] or not (3.0 < w / max(h, 1) < 7.0):
        return None
    p = c.reshape(-1, 2).astype(np.float32)
    s, d = p.sum(1), p[:, 0] - p[:, 1]
    return np.float32([p[np.argmin(s)], p[np.argmax(d)], p[np.argmax(s)], p[np.argmin(d)]]), c


def warp(img, quad):
    dst = np.float32([[0, 0], [WARP_W, 0], [WARP_W, WARP_H], [0, WARP_H]])
    M = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, M, (WARP_W, WARP_H)), M


# ----------------------------------------------------------------------------- grid fit
_R, _C, _K, _J = np.meshgrid(np.arange(2), np.arange(16), np.arange(9), np.arange(6), indexing='ij')  # k=8, j=5 are gaps


def grid_points(p):
    x0, y0, pc, dx, pr, dy, sh, rot = p
    yy = y0 + pr * _R + dy * _K
    xx = x0 + pc * _C + dx * _J + sh * (yy - y0)
    return xx, yy + rot * (xx - x0)


def bil(img, x, y):
    return cv2.remap(img, x.astype(np.float32).reshape(1, -1), y.astype(np.float32).reshape(1, -1),
                     cv2.INTER_LINEAR).reshape(x.shape)


def contrast_map(gray):
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((101, 101), np.uint8))
    bg = cv2.GaussianBlur(bg, (61, 61), 0)
    return np.clip((bg - gray) / np.maximum(bg, 1), 0, 1)


def fit_grid(cmb, T):
    on = np.zeros(_R.shape, bool)
    on[:, :, :8, :5] = T

    def score(p):
        v = bil(cmb, *grid_points(p))
        return -(v[on].mean() - v[~on].mean())

    best = min((score(P0 + [dx, dy, 0, 0, 0, 0, 0, 0]), P0 + [dx, dy, 0, 0, 0, 0, 0, 0])
               for dx in range(-24, 25, 3) for dy in range(-15, 16, 3))[1]
    for _ in range(2):
        best = minimize(score, best, method='Nelder-Mead', options=dict(maxiter=3000, xatol=0.05, fatol=1e-6)).x
    xx, yy = (a.copy() for a in grid_points(best))
    gscore = -score(best)
    # per-cell refinement (shift + scale), then outlier cells snap to their neighbours' correction
    D = np.full((2, 16, 4), np.nan)
    base = (xx.copy(), yy.copy())
    for r in range(2):
        for c in range(16):
            t = np.zeros((9, 6), bool)
            t[:8, :5] = T[r, c]
            if t.sum() < 3:
                continue
            X0, Y0 = xx[r, c], yy[r, c]
            cx, cy = X0[:8, :5].mean(), Y0[:8, :5].mean()

            def sc(d):
                v = bil(cmb, cx + (X0 - cx) * d[2] + d[0], cy + (Y0 - cy) * d[3] + d[1])
                return v[t].mean() - v[~t].mean()
            d0 = max((sc(d), d) for d in [(dx, dy, s1, s2) for dx in range(-8, 9, 2) for dy in range(-8, 9, 2)
                                          for s1 in (0.95, 1.0, 1.05, 1.1) for s2 in (0.96, 1.0, 1.04)])[1]
            st = (-1.5, -1, -.5, 0, .5, 1, 1.5)
            d = max((sc(d), d) for d in [(d0[0] + a, d0[1] + b, d0[2] + e, d0[3]) for a in st for b in st
                                         for e in (-.03, 0, .03)])[1]
            D[r, c] = d
    # smooth distortion trend over the glass: dx, dy ~ quadratic in column (+ row offset), fitted robustly
    ok = ~np.isnan(D[:, :, 0])
    rr, cc = np.nonzero(ok)
    trend = np.zeros((2, 16, 4)); trend[:, :, 2:] = np.nanmedian(D[:, :, 2:].reshape(-1, 2), 0) if ok.any() else 1
    allr, allc = np.meshgrid(np.arange(2), np.arange(16), indexing='ij')
    for q in (0, 1):
        if len(rr) == 0:
            continue
        deg = 2 if len(set(cc)) >= 5 else (1 if len(set(cc)) >= 2 else 0)
        basis = lambda r_, c_: np.stack([np.ones_like(c_, float)] + [c_ ** e for e in range(1, deg + 1)] +
                                        ([r_.astype(float)] if len(set(rr)) == 2 else []), -1)
        A, v = basis(rr, cc), D[rr, cc, q]
        keep = np.ones(len(v), bool)
        for _ in range(3):
            coef = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
            keep = np.abs(v - A @ coef) < max(2.5, 2.5 * np.std(v[keep] - A[keep] @ coef))
        trend[:, :, q] = basis(allr, allc) @ coef
    for r in range(2):
        for c in range(16):
            med = trend[r, c]
            d = D[r, c]
            if np.isnan(d[0]) or abs(d[0] - med[0]) > 3 or abs(d[1] - med[1]) > 3 or abs(d[2] - med[2]) > 0.05 \
                    or abs(d[3] - med[3]) > 0.05:
                d = med
            X0, Y0 = base[0][r, c], base[1][r, c]
            cx, cy = X0[:8, :5].mean(), Y0[:8, :5].mean()
            xx[r, c] = cx + (X0 - cx) * d[2] + d[0]
            yy[r, c] = cy + (Y0 - cy) * d[3] + d[1]
    return best, gscore, xx[:, :, :8, :5], yy[:, :, :8, :5]


# ----------------------------------------------------------------------------- measurement
def measure_dots(gray, xx, yy, dxp, dyp):
    """contrast of each dot vs a background plane fitted on the gaps around its cell"""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    H, W = g.shape
    ys, xs = np.mgrid[0:H, 0:W]
    Q = np.zeros(xx.shape)
    hx, hy = int(dxp * 0.28), int(dyp * 0.28)
    for r in range(2):
        for c in range(16):
            X, Y = xx[r, c], yy[r, c]
            L, Rr = X[:, 0].mean() - dxp / 2, X[:, 4].mean() + dxp / 2
            T_, B_ = Y[0].mean() - dyp / 2, Y[7].mean() + dyp / 2
            gx = dxp * 0.35
            m = np.zeros_like(g, bool)
            m[max(int(T_), 0):int(B_), max(int(L - gx - 5), 0):max(int(L - gx), 0)] = True
            m[max(int(T_), 0):int(B_), int(Rr + gx):int(Rr + gx + 5)] = True
            m[max(int(T_ - dyp * .45 - 4), 0):max(int(T_ - dyp * .45), 0), int(L):int(Rr)] = True
            m[int(B_ + dyp * .45):int(B_ + dyp * .45 + 4), int(L):int(Rr)] = True
            px, py, v = xs[m], ys[m], g[m]
            A = np.c_[np.ones_like(px), px, py].astype(np.float64)
            coef = np.linalg.lstsq(A, v, rcond=None)[0]
            res = v - A @ coef
            keep = np.abs(res) < 2.5 * np.std(res) + 1e-6
            coef = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
            for k in range(8):
                for j in range(5):
                    x, y = X[k, j], Y[k, j]
                    d = g[max(int(y) - hy, 0):int(y) + hy + 1, max(int(x) - hx, 0):int(x) + hx + 1].mean()
                    b = coef[0] + coef[1] * x + coef[2] * y
                    Q[r, c, k, j] = (b - d) / max(b, 1)
    return Q


def expected_contrast(Q, T, xx, yy):
    """Expected lit-dot contrast for each cell, from a robust plane fitted on the NEIGHBOURING cells
    (2 nearest non-blank cells on each side, same row). Excluding the cell itself means a
    uniformly dim / dead cell is still judged against healthy neighbours, while the plane
    follows glare and backlight gradients across the glass."""
    E = np.zeros(Q.shape)
    glob_med = np.median(Q[T]) if T.any() else 0.1
    for r in range(2):
        lit = [cc for cc in range(16) if T[r, cc].any()]
        for c in range(16):
            left = [cc for cc in lit if cc < c][-2:]
            right = [cc for cc in lit if cc > c][:2]
            cs = left + right
            if len(cs) < 2:
                cs = cs + [cc for cc in range(16) if T[1 - r, cc].any() and abs(cc - c) <= 2]
            if not cs:
                E[r, c] = glob_med
                continue
            rows = [r if T[r, cc].any() and cc in left + right else 1 - r for cc in cs]
            v = np.concatenate([Q[rr, cc][T[rr, cc]] for rr, cc in zip(rows, cs)])
            x = np.concatenate([xx[rr, cc][T[rr, cc]] for rr, cc in zip(rows, cs)])
            y = np.concatenate([yy[rr, cc][T[rr, cc]] for rr, cc in zip(rows, cs)])
            keep = v > 0.5 * np.median(v)          # ignore defective dots in the neighbours
            if keep.sum() < 4:
                keep = np.ones(len(v), bool)
            A = np.c_[np.ones_like(x), x - xx[r, c].mean()]
            coef = np.linalg.lstsq(A[keep], v[keep], rcond=None)[0]
            # do not extrapolate a slope beyond the neighbours' own range of values
            lo, hi = np.percentile(v[keep], 10), np.percentile(v[keep], 90)
            E[r, c] = np.clip(coef[0] + coef[1] * (xx[r, c] - xx[r, c].mean()), lo, hi)
    return E


def blur_response(T, xx, yy, dxp, dyp, Q, shape, cm):
    """Predicted response of every dot after camera blur: renders the expected screen,
    blurs it with the sigma that best explains this photo, samples it like measure_dots.
    Isolated dots (colon, corners) read dimmer under blur; this keeps them from false fails
    and also predicts how much light bleeds into dots that should be off."""
    H, W = shape
    canvas = np.zeros((H, W), np.float32)
    hx, hy = dxp * 0.41, dyp * 0.42
    for r, c, k, j in zip(*np.nonzero(T)):
        x, y = xx[r, c, k, j], yy[r, c, k, j]
        cv2.rectangle(canvas, (int(round(x - hx)), int(round(y - hy))), (int(round(x + hx)), int(round(y + hy))), 1.0, -1)
    sx, sy = int(dxp * 0.28), int(dyp * 0.28)
    y0, y1 = int(max(yy.min() - dyp, 0)), int(min(yy.max() + dyp, H))
    x0, x1 = int(max(xx.min() - dxp, 0)), int(min(xx.max() + dxp, W))
    target = cm[y0:y1, x0:x1]
    best = None
    for sig in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.5, 5.5, 7.0):   # PSF: best match of blurred render to the photo
        b = cv2.GaussianBlur(canvas, (0, 0), sig)
        bb = b[y0:y1, x0:x1]
        a = float((bb * target).sum() / max((bb * bb).sum(), 1e-6))
        err = float(((a * bb - target) ** 2).sum())
        if best is None or err < best[0]:
            best = (err, sig, bil(cv2.blur(b, (2 * sx + 1, 2 * sy + 1)), xx, yy))
    f = best[2]
    full = np.median(f[T]) if T.any() else 1.0
    return f / max(full, 1e-3), best[1]


def check_leds(img, cnt):
    x, y, w, h = cv2.boundingRect(cnt)
    x0, x1 = max(0, int(x - 0.4 * w)), max(0, int(x - 0.02 * w))
    y0, y1 = max(0, int(y - 0.8 * h)), min(img.shape[0], int(y + 1.8 * h))
    if x1 - x0 < 10:
        return {"red": 0, "green": 0, "roi": None}
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)
    red = ((H < 10) | (H > 170)) & (S > 120) & (V > 170)
    grn = (H > 25) & (H < 90) & (S > 100) & (V > 170)
    return {"red": int(red.sum()), "green": int(grn.sum()), "roi": (x0, y0, x1, y1)}


# ----------------------------------------------------------------------------- inspection
def inspect(img, screen):
    out = {"screen": screen, "result": "FAIL", "reasons": [], "defects": []}
    found = find_lcd(img)
    if found is None:
        out["reasons"].append("LCD / backlight not found")
        return out, None
    quad, cnt = found
    w, M = warp(img, quad)
    gray = cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cmb = cv2.blur(contrast_map(gray), (7, 9))
    T = template(SCREENS[screen])
    p, fscore, xx, yy = fit_grid(cmb, T)
    Q = measure_dots(gray, xx, yy, p[3], p[5])
    F, sigma = blur_response(T, xx, yy, p[3], p[5], Q, gray.shape, contrast_map(gray))
    Qn = np.where(T, Q / np.maximum(F, 0.2), Q)           # lit dots: remove blur effect
    E = expected_contrast(Qn, T, xx, yy)
    ratio = np.where(T, Qn / np.maximum(E, 1e-3),          # lit dots: fraction of expected brightness
                     (Q - F * E) / np.maximum(E, 1e-3))    # off dots: light beyond predicted blur bleed
    backlight = float(np.median(gray))
    med_c = float(np.median(Q[T]))
    out.update(blur_sigma=sigma, fit_score=round(float(fscore), 3), backlight=round(backlight, 1), dot_contrast=round(med_c, 3))

    if fscore < FIT_MIN:
        out["reasons"].append(f"expected '{screen}' screen not found (fit {fscore:.3f})")
    if backlight < BACKLIGHT_MIN:
        out["reasons"].append(f"backlight too dim ({backlight:.0f} < {BACKLIGHT_MIN})")
    if med_c < CONTRAST_MIN:
        out["reasons"].append(f"characters too faint (contrast {med_c:.3f} < {CONTRAST_MIN})")

    lines = [l.ljust(16)[:16] for l in SCREENS[screen]]
    for r in range(2):
        for c in range(16):
            miss, weak, extra = [], [], []
            for k in range(8):
                for j in range(5):
                    q = float(ratio[r, c, k, j])
                    if T[r, c, k, j]:
                        if q < MISSING: miss.append((k, j, q))
                        elif q < WEAK: weak.append((k, j, q))
                    elif q > EXTRA:
                        extra.append((k, j, q))
            if miss or weak or extra:
                ch = lines[r][c]
                name = "block" if ch == "\x7f" else repr(ch)
                parts = []
                if miss: parts.append(f"{len(miss)} dot(s) not glowing")
                if weak: parts.append(f"{len(weak)} dot(s) half glowing")
                if extra: parts.append(f"{len(extra)} extra dot(s) lit")
                n_on = int(T[r, c].sum())
                if n_on and len(miss) == n_on: parts = ["character missing"]
                out["defects"].append({"row": r + 1, "col": c + 1, "expected": name, "reason": ", ".join(parts),
                                       "missing": [(k + 1, j + 1) for k, j, _ in miss],
                                       "weak": [(k + 1, j + 1) for k, j, _ in weak],
                                       "extra": [(k + 1, j + 1) for k, j, _ in extra]})
    if out["defects"]:
        out["reasons"].append(f"{len(out['defects'])} cell(s) defective")
    led = None
    if LED_CHECK.get(screen):
        led = check_leds(img, cnt)
        out["led_pixels"] = {"red": led["red"], "green": led["green"]}
        if led["red"] < LED_MIN_PIXELS["red"]:
            out["reasons"].append("red DC-BUS LED not glowing")
        if led["green"] < LED_MIN_PIXELS["green"]:
            out["reasons"].append("green +5V LED not glowing")
    out["result"] = "PASS" if not out["reasons"] else "FAIL"
    return out, dict(img=img, warp=w, M=M, quad=quad, xx=xx, yy=yy, p=p, ratio=ratio, T=T, led=led)


# ----------------------------------------------------------------------------- drawing
RED, ORANGE, MAGENTA, GREEN, WHITE = (0, 0, 255), (0, 140, 255), (255, 0, 255), (0, 170, 0), (255, 255, 255)


def annotate(res, ctx, title):
    ok = res["result"] == "PASS"
    col = GREEN if ok else RED
    if ctx is None:
        canvas = np.full((300, 1600, 3), 40, np.uint8)
    else:
        w = ctx["warp"].copy()
        xx, yy, p = ctx["xx"], ctx["yy"], ctx["p"]
        dx, dy = p[3] * 0.42, p[5] * 0.42
        for d in res["defects"]:
            r, c = d["row"] - 1, d["col"] - 1
            X, Y = xx[r, c], yy[r, c]
            x0, x1 = int(X.min() - p[3] * .7), int(X.max() + p[3] * .7)
            y0, y1 = int(Y.min() - p[5] * .7), int(Y.max() + p[5] * .7)
            cv2.rectangle(w, (x0, y0), (x1, y1), RED, 3)
            cv2.putText(w, f"R{r+1}C{c+1}", (x0, max(y0 - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 2)
            for kind, colr in (("missing", RED), ("weak", ORANGE)):
                for k, j in d[kind]:
                    x, y = X[k - 1, j - 1], Y[k - 1, j - 1]
                    cv2.line(w, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), colr, 3)
                    cv2.line(w, (int(x - dx), int(y + dy)), (int(x + dx), int(y - dy)), colr, 3)
            for k, j in d["extra"]:
                x, y = X[k - 1, j - 1], Y[k - 1, j - 1]
                cv2.rectangle(w, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), MAGENTA, 2)
        cv2.rectangle(w, (0, 0), (WARP_W - 1, WARP_H - 1), col, 6)
        # original with ROI and failing cells projected back
        img = ctx["img"].copy()
        cv2.polylines(img, [ctx["quad"].astype(np.int32)], True, col, 6)
        Minv = np.linalg.inv(ctx["M"])
        for d in res["defects"]:
            r, c = d["row"] - 1, d["col"] - 1
            X, Y = xx[r, c], yy[r, c]
            box = np.float32([[X.min() - p[3] * .7, Y.min() - p[5] * .7], [X.max() + p[3] * .7, Y.min() - p[5] * .7],
                              [X.max() + p[3] * .7, Y.max() + p[5] * .7], [X.min() - p[3] * .7, Y.max() + p[5] * .7]])
            pb = cv2.perspectiveTransform(box[None], Minv)[0].astype(np.int32)
            cv2.polylines(img, [pb], True, RED, 5)
        if ctx["led"] and ctx["led"]["roi"]:
            x0, y0, x1, y1 = ctx["led"]["roi"]
            ledok = not any("LED not" in s for s in res["reasons"])
            cv2.rectangle(img, (x0, y0), (x1, y1), GREEN if ledok else RED, 4)
        th = int(img.shape[0] * WARP_W / img.shape[1])
        canvas = np.vstack([w, np.full((10, WARP_W, 3), 40, np.uint8), cv2.resize(img, (WARP_W, th))])
    # header
    lines = [f"{title}   [{res['screen'].upper()}]   {res['result']}"]
    if ok:
        lines.append("All dots / characters glowing with good brightness")
    else:
        lines += res["reasons"]
        for d in res["defects"][:8]:
            lines.append(f"  Row {d['row']} Col {d['col']} ({d['expected']}): {d['reason']}")
        if len(res["defects"]) > 8:
            lines.append(f"  ... +{len(res['defects']) - 8} more (see results.json)")
    hh = 50 + 34 * (len(lines) - 1) + 20
    head = np.full((hh, WARP_W, 3), 30, np.uint8)
    cv2.rectangle(head, (0, 0), (WARP_W, 48), col, -1)
    cv2.putText(head, lines[0], (14, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.05, WHITE, 2)
    for i, s in enumerate(lines[1:]):
        cv2.putText(head, s, (14, 82 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, WHITE, 2)
    return np.vstack([head, canvas])


# ----------------------------------------------------------------------------- main
def auto_screen(img):
    found = find_lcd(img)
    if found is None:
        return "dots"
    w, _ = warp(img, found[0])
    cmb = cv2.blur(contrast_map(cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32)), (7, 9))
    scores = {}
    for s in SCREENS:
        T = template(SCREENS[s])
        on = np.zeros(_R.shape, bool); on[:, :, :8, :5] = T
        def score(p):
            v = bil(cmb, *grid_points(p)); return v[on].mean() - v[~on].mean()
        scores[s] = max(score(P0 + [dx, dy, 0, 0, 0, 0, 0, 0]) for dx in range(-24, 25, 3) for dy in range(-15, 16, 3))
    return max(scores, key=scores.get)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--seq", nargs=4, metavar=("DOTS", "ALNUM", "KEYS", "LEDS"))
    g.add_argument("--type", choices=list(SCREENS))
    g.add_argument("--auto", action="store_true")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.seq:
        jobs = list(zip(a.seq, SEQ_ORDER))
    else:
        jobs = [(f, a.type) for f in a.images] if a.type else [(f, None) for f in a.images]
    allres = []
    for i, (f, screen) in enumerate(jobs, 1):
        img = cv2.imread(f)
        if img is None:
            print(f"cannot read {f}"); continue
        screen = screen or auto_screen(img)
        res, ctx = inspect(img, screen)
        res["image"] = os.path.basename(f)
        name = os.path.splitext(os.path.basename(f))[0]
        cv2.imwrite(os.path.join(a.out, f"{i:02d}_{screen}_{res['result']}_{name}.jpg"),
                    annotate(res, ctx, f"#{i} {name}"), [cv2.IMWRITE_JPEG_QUALITY, 88])
        allres.append(res)
        print(f"#{i:02d} {res['image']:28s} {screen:6s} {res['result']}  " + "; ".join(res["reasons"]))
        for d in res["defects"]:
            print(f"      R{d['row']}C{d['col']} {d['expected']}: {d['reason']}  missing={d['missing']} weak={d['weak']} extra={d['extra']}")
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(allres, fh, indent=1, default=float)
    with open(os.path.join(a.out, "results.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["image", "screen", "result", "reasons", "defective_cells", "backlight", "dot_contrast", "fit_score"])
        for r in allres:
            wr.writerow([r["image"], r["screen"], r["result"], " | ".join(r["reasons"]),
                         " ".join(f"R{d['row']}C{d['col']}" for d in r["defects"]),
                         r.get("backlight"), r.get("dot_contrast"), r.get("fit_score")])
    if a.seq:
        overall = "PASS" if all(r["result"] == "PASS" for r in allres) else "FAIL"
        print(f"BOARD RESULT: {overall}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

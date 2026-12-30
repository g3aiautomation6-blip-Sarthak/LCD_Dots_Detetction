"""End-to-end inspection of one photo / camera frame."""

import time
from dataclasses import asdict, dataclass, field, fields

import cv2
import numpy as np

from . import font
from .grid import fit_lattice, fit_rows_to_template, refine_with_template
from .leds import read_leds
from .locate import WARP_W, LcdCutOff, LcdNotFound, contrast_map, locate_lcd, locate_unlit_lcd
from .plan import TestPlan, check_screen, identify, led_issues, match_score, template
from .reader import read_lcd
from .spots import find_spots

PASS, FAIL, RETAKE = "PASS", "FAIL", "RETAKE"
MAX_UNREADABLE_FOR_VERDICT = 3   # this many unreadable cells -> RETAKE instead of FAIL


@dataclass
class InspectionResult:
    source: str
    verdict: str = RETAKE
    reasons: list = field(default_factory=list)
    screen_id: str = ""
    screen_title: str = ""
    screen_match: float = 0.0
    lines: list = field(default_factory=list)
    expected_lines: list = field(default_factory=list)
    cell_issues: list = field(default_factory=list)
    leds: list = field(default_factory=list)
    backlight: float = 0.0          # median grey level of the LCD glass
    lit_contrast: float = 0.0       # median contrast of the dots that should glow
    detected_screen: str = ""       # screen recognised in the photo (when the screen was forced)
    dot_px: float = 0.0             # size of one LCD dot in camera pixels (resolution check)
    spots: list = field(default_factory=list)   # screen-off check: black spots on the glass
    seconds: float = 0.0
    # heavy objects for drawing; not serialised
    _window: object = None
    _lattice: object = None
    _reading: object = None

    def to_dict(self):
        d = {f.name: getattr(self, f.name) for f in fields(self) if not f.name.startswith("_")}
        d["cell_issues"] = [asdict(i) for i in self.cell_issues]
        d["lines"] = [ln.replace(font.FULL_BLOCK, "#") for ln in self.lines]
        d["expected_lines"] = [ln.replace(font.FULL_BLOCK, "#") for ln in self.expected_lines]
        for ci in d["cell_issues"]:
            for k in ("expected", "got"):
                ci[k] = ci[k].replace(font.FULL_BLOCK, "#")
        return d


def _row_quality(reading, r):
    """(unreadable cells, blank cells, summed glyph distance) of one row."""
    cells = [reading.cell(r, c) for c in range(16)]
    return (sum(c.char == "?" for c in cells), sum(c.char == " " for c in cells),
            sum(min(c.distance, 8) for c in cells))


def _clearly_better(new, old):
    """A one-dot shift is only taken when it makes at least 2 more cells readable
    without turning any into blanks (a grid slid onto empty glass reads as blanks)."""
    return new[0] <= old[0] - 2 and new[1] <= old[1] and new[2] < old[2]


def fix_dot_slip(warped, lattice, reading):
    """On low-resolution photos the fit can land a whole dot off (every glyph
    then reads one dot row / column shifted and nothing matches).  Try each row
    shifted by one dot in x and y and keep the shift where the characters read
    best.  Zero shift wins ties, so a good fit is never moved."""
    dxp, dyp = lattice.dot_pitch
    best = {r: (_row_quality(reading, r), (0, 0)) for r in range(lattice.rows.shape[0])}
    base_rows = lattice.rows.copy()
    for sx in (-1, 0, 1):
        for sy in (-1, 0, 1):
            if sx == sy == 0:
                continue
            lattice.rows = base_rows.copy()
            lattice.rows[:, 0] += sx * dxp
            lattice.rows[:, 1] += sy * dyp
            rd = read_lcd(warped, lattice)
            for r in best:
                q = _row_quality(rd, r)
                if _clearly_better(q, best[r][0]):
                    best[r] = (q, (sx, sy))
    lattice.rows = base_rows.copy()
    moved = False
    for r, (_, (sx, sy)) in best.items():
        if sx or sy:
            lattice.rows[r, 0] += sx * dxp
            lattice.rows[r, 1] += sy * dyp
            moved = True
    return read_lcd(warped, lattice) if moved else reading


MAX_SPOTS_WHEN_OFF = 30    # more dark blobs than this on "unlit" glass means characters are showing


def inspect_spots(img, plan, screen, res, t0):
    """Screen-off step: the display must be dark (no backlight, no characters) and the glass
    must have no black spots."""
    res.screen_id, res.screen_title, res.screen_match = screen.id, screen.title, 1.0
    try:
        win = locate_unlit_lcd(img)
    except LcdNotFound:
        try:
            locate_lcd(img)
            res.reasons.append("the display is ON: switch it off for the spot check, then retake")
        except LcdNotFound:
            res.reasons.append("LCD glass not found: keep the whole LCD and its black frame in view")
        res.seconds = round(time.perf_counter() - t0, 2)
        return res
    q = plan.quality
    spots, level = find_spots(win.warped, q.spot_rel, q.spot_min_diff, q.spot_min_area)
    res._window = win
    res.backlight = round(level, 1)
    res.leds = [dict(key=l.key, name=l.name, state=l.state, lit_fraction=round(float(l.lit_fraction), 3),
                     hue_ok=bool(l.hue_ok), colour=l.colour, expected="ANY",
                     centre=[round(float(v), 1) for v in l.centre], radius=round(float(l.radius), 1))
                for l in read_leds(img, win, plan.leds)]
    if len(spots) > MAX_SPOTS_WHEN_OFF:
        res.verdict = RETAKE
        res.reasons.append("characters are showing on the glass: switch the display off for the spot check, "
                           "then retake")
    else:
        res.spots = [asdict(s) for s in spots]
        res.reasons = [s.describe() for s in spots]
        res.verdict = FAIL if spots else PASS
    res.seconds = round(time.perf_counter() - t0, 2)
    return res


def inspect_image(img, plan: TestPlan = None, source="frame", screen_id=None):
    """Inspect a BGR image. If screen_id is given the screen is not auto-identified."""
    t0 = time.perf_counter()
    plan = plan or TestPlan.load()
    res = InspectionResult(source=source)
    if img is None:
        res.reasons.append("image could not be read")
        return res
    spot_screen = next((s for s in plan.screens if s.kind == "spots"), None)
    if screen_id and plan.screen(screen_id).kind == "spots":
        return inspect_spots(img, plan, plan.screen(screen_id), res, t0)

    try:
        win = locate_lcd(img)
    except LcdCutOff as e:
        res.reasons.append(str(e))
        res.seconds = time.perf_counter() - t0
        return res
    except LcdNotFound as e:
        if not screen_id and spot_screen is not None:
            try:                                   # display off: this is the spot-check photo
                locate_unlit_lcd(img)
                return inspect_spots(img, plan, spot_screen, res, t0)
            except LcdNotFound:
                pass
        res.reasons.append(f"{e} (backlight off, or board not in view)")
        res.seconds = time.perf_counter() - t0
        return res

    R = contrast_map(win.warped)
    lattice = fit_lattice(R)
    reading = read_lcd(win.warped, lattice)
    reading = fix_dot_slip(win.warped, lattice, reading)

    wrong_slot = None
    if screen_id:
        screen = plan.screen(screen_id)
        match = match_score(screen, reading)
        # the operator chose the screen: make sure the photo is not of another one
        seen, seen_match = identify(plan, reading)
        res.detected_screen = seen.id if seen_match >= plan.identify_min_match else "UNKNOWN"
        if seen.id != screen.id and seen_match >= plan.identify_min_match and seen_match > match + 0.2:
            wrong_slot = (f"this photo shows the '{seen.title}' screen, not '{screen.title}': "
                          "wrong photo for this step, retake or swap it")
    else:
        screen, match = identify(plan, reading)

    # second pass: tighten the grid on the expected glyphs, then read again
    if match >= plan.identify_min_match or screen_id:
        T = template(screen)
        fit_rows_to_template(R, lattice, T)
        refine_with_template(R, lattice, T)
        reading = read_lcd(win.warped, lattice)
        match = match_score(screen, reading)
    res._window, res._lattice, res._reading = win, lattice, reading
    lcd_px = float(np.linalg.norm(win.quad[1] - win.quad[0]))      # LCD width in the photo
    res.dot_px = round(float(lattice.dot_pitch[0]) * lcd_px / WARP_W, 1)
    res.lines = reading.lines
    res.backlight = round(float(np.median(cv2.cvtColor(win.warped, cv2.COLOR_BGR2GRAY))), 1)
    res.screen_id, res.screen_title, res.screen_match = screen.id, screen.title, round(match, 3)
    res.expected_lines = [ln.replace("#", font.FULL_BLOCK) for ln in screen.lines]

    leds = read_leds(img, win, plan.leds)
    res.leds = [dict(key=l.key, name=l.name, state=l.state, lit_fraction=round(float(l.lit_fraction), 3),
                     hue_ok=bool(l.hue_ok), colour=l.colour,
                     expected=str(screen.leds.get(l.key, "ANY")).upper()
                     if match >= plan.identify_min_match or screen_id else "ANY",
                     centre=[round(float(v), 1) for v in l.centre], radius=round(float(l.radius), 1)) for l in leds]

    fails, retakes = [], []
    unreadable = sum(c.char == "?" for c in reading.cells)
    if match < plan.identify_min_match and not screen_id:
        res.screen_id = "UNKNOWN"
        if unreadable > 4:
            retakes.append(f"display unreadable ({unreadable} of 32 cells), photo probably blurred")
        else:
            fails.append("display shows none of the expected test screens: " +
                         " / ".join(repr(l) for l in reading.lines))
    else:
        chk = check_screen(plan, screen, reading, match, dot_px=res.dot_px)
        res.cell_issues = chk.issues
        res.lit_contrast = round(chk.lit_contrast, 3)
        for i in chk.issues:
            (retakes if i.kind == "unreadable" else fails).append(i.describe())
        if chk.lit_contrast < plan.quality.contrast_min:
            fails.insert(0, f"characters too faint (contrast {chk.lit_contrast:.3f} < {plan.quality.contrast_min})")

    if res.backlight < plan.quality.backlight_min:
        fails.insert(0, f"backlight too dim (grey level {res.backlight:.0f} < {plan.quality.backlight_min:.0f})")

    # LED expectations belong to a screen: if the screen could not be recognised, the best guess
    # (often the LED screen) must not demand LEDs that the real screen does not need
    if res.screen_id != "UNKNOWN":
        for sev, msg in led_issues(screen, leds, plan):
            (fails if sev == FAIL else retakes).append(msg)

    n_unreadable = sum(i.kind == "unreadable" for i in res.cell_issues)
    if wrong_slot:
        res.verdict = RETAKE
        fails, retakes = [], [wrong_slot]
        res.cell_issues = []
    elif n_unreadable >= MAX_UNREADABLE_FOR_VERDICT:
        # too much of the display could not be read: findings are provisional
        res.verdict = RETAKE
        retakes.insert(0, f"photo too blurred / low quality: {n_unreadable} cells unreadable, "
                          "retake before judging (findings below are provisional)")
    elif fails:
        res.verdict = FAIL
    elif retakes:
        res.verdict = RETAKE
    else:
        res.verdict = PASS
    res.reasons = (retakes[:1] + fails + retakes[1:]) if res.verdict == RETAKE else fails + retakes
    res.seconds = round(time.perf_counter() - t0, 2)
    return res


def inspect_file(path, plan=None, screen_id=None):
    return inspect_image(cv2.imread(str(path)), plan, source=str(path), screen_id=screen_id)

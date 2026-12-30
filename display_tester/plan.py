"""Test plan loading, screen identification and per-screen verdicts."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import font
from .grid import COLS, DOTS_X, DOTS_Y, ROWS
from .leds import LedSpec, NOT_VISIBLE
from .paths import plan_path

WILDCARD = "*"
BLOCK_CODE = "#"


@dataclass
class Screen:
    id: str
    title: str
    lines: list
    leds: dict
    kind: str = "text"       # "text": characters are read and graded; "spots": display off, glass checked for black spots

    def expected(self, row, col):
        ch = self.lines[row][col] if col < len(self.lines[row]) else " "
        return font.FULL_BLOCK if ch == BLOCK_CODE else ch


@dataclass
class Quality:
    backlight_min: float = 100     # median grey level of the LCD glass
    contrast_min: float = 0.08     # median contrast of the dots that should be lit
    missing: float = 0.30          # lit dot below 30 % of expected contrast -> not glowing
    weak: float = 0.50             # lit dot below 50 % -> half glowing
    extra: float = 0.60            # dark dot above 60 % of expected contrast -> wrongly lit
    # Low-resolution photos (few camera pixels per LCD dot) blur fine detail, so a
    # healthy lone dot can measure under 50 %.  Below low_res_dot_px pixels per dot
    # the half-glowing limit is relaxed; dead dots (near 0 %) are still caught.
    low_res_dot_px: float = 8.0
    low_res_weak: float = 0.40
    # A lit dot is dark on this LCD, so a black spot (dirt, ink, a crack, leaked liquid crystal)
    # looks "extra well lit".  Healthy dots stay below ~1.9x the neighbours' contrast;
    # dark_spot_dots or more dots above dark_spot x expected in one cell -> dark spot.
    dark_spot: float = 2.2
    dark_spot_dots: int = 2
    # Screen-off spot check: a spot is a blob on the unlit glass darker than its surroundings by
    # spot_rel (share of the local glass level) and spot_min_diff grey levels, at least
    # spot_min_area pixels in the straightened 1600 x 340 glass (one LCD dot is about 170).
    spot_rel: float = 0.15
    spot_min_diff: float = 18
    spot_min_area: int = 40


@dataclass
class TestPlan:
    board: str
    leds: list
    screens: list
    identify_min_match: float = 0.5
    confident_distance: int = 1
    quality: Quality = field(default_factory=Quality)

    @classmethod
    def load(cls, path=None):
        data = json.loads(Path(path or plan_path()).read_text(encoding="utf-8"))
        screens = []
        for s in data["screens"]:
            lines = [ln.ljust(COLS)[:COLS] for ln in s["lines"]]
            if len(lines) != ROWS:
                raise ValueError(f"screen {s['id']}: expected {ROWS} lines")
            screens.append(Screen(s["id"], s.get("title", s["id"]), lines, s.get("leds", {}), s.get("kind", "text")))
        leds = [LedSpec(**d) for d in data["leds"]]
        return cls(data.get("board", ""), leds, screens,
                   data.get("identify_min_match", 0.5), data.get("confident_distance", 1),
                   Quality(**data.get("quality", {})))

    def screen(self, sid):
        return next(s for s in self.screens if s.id == sid)


@dataclass
class CellIssue:
    row: int
    col: int
    expected: str
    got: str
    distance: int
    missing_dots: int        # should glow but dark
    weak_dots: int           # should glow but only half bright
    extra_dots: int          # should be dark but lit
    kind: str                # "wrong_char" | "dot_defect" | "char_missing" | "unreadable"
    dots: dict = field(default_factory=dict)   # {"missing"|"weak"|"extra"|"dark": [(row, col) 0-based]}
    dark_dots: int = 0       # covered by a dark spot (far darker than any healthy lit dot)

    def describe(self):
        exp = "block" if self.expected == font.FULL_BLOCK else repr(self.expected)
        got = "block" if self.got == font.FULL_BLOCK else repr(self.got)
        pos = f"row {self.row + 1} col {self.col + 1}"
        if self.kind == "unreadable":
            return f"{pos}: unreadable (expected {exp})"
        if self.kind == "char_missing":
            return f"{pos}: character {exp} missing"
        if self.kind == "wrong_char":
            return f"{pos}: shows {got}, expected {exp}"
        def where(key):
            pts = self.dots.get(key, [])
            s = " ".join(f"r{r + 1}c{c + 1}" for r, c in pts[:4])
            return f" [{s}{' ...' if len(pts) > 4 else ''}]" if pts else ""
        parts = []
        if self.missing_dots:
            parts.append(f"{self.missing_dots} dot(s) not glowing{where('missing')}")
        if self.weak_dots:
            parts.append(f"{self.weak_dots} dot(s) half glowing{where('weak')}")
        if self.extra_dots:
            parts.append(f"{self.extra_dots} extra dot(s) lit{where('extra')}")
        if self.dark_dots:
            parts.append(f"dark spot over {self.dark_dots} dot(s){where('dark')}: dirt on the glass or LCD damage")
        return f"{pos} ({exp}): " + ", ".join(parts)


@dataclass
class ScreenCheck:
    screen_id: str
    match: float                     # share of fixed cells showing the expected character
    issues: list = field(default_factory=list)
    lit_contrast: float = 0.0        # median contrast of dots that should glow


def match_score(screen, reading):
    total = hit = 0
    for r in range(ROWS):
        for c in range(COLS):
            exp = screen.expected(r, c)
            if exp == WILDCARD:
                continue
            total += 1
            hit += reading.cell(r, c).char == exp
    return hit / max(total, 1)


def identify(plan, reading):
    """Best-matching screen and its score."""
    scored = [(match_score(s, reading), s) for s in plan.screens if s.kind == "text"]
    score, screen = max(scored, key=lambda t: t[0])
    return screen, score


def _templates(screen):
    T = np.zeros((ROWS, COLS, DOTS_Y, DOTS_X), bool)
    known = np.zeros((ROWS, COLS), bool)
    for r in range(ROWS):
        for c in range(COLS):
            g = font.render(screen.expected(r, c))
            if g is not None:
                T[r, c] = g.astype(bool)
                known[r, c] = True
    return T, known


def template(screen):
    """(ROWS, COLS, 8, 5) bool map of the dots the screen should light."""
    return _templates(screen)[0]


def expected_levels(T, reading):
    """Expected lit-dot contrast for every cell and dot row, taken from the nearest
    healthy NEIGHBOURING cells (2 on each side, same row; the other row if needed).

    Excluding the cell itself means a uniformly dim or dead cell is still judged
    against good neighbours; working per dot row follows the vertical brightness
    gradient of the panel, and nearby cells follow glare across the glass."""
    L = np.stack([np.stack([reading.cell(r, c).levels for c in range(COLS)]) for r in range(ROWS)])
    all_lit = L[T]
    fallback = float(np.median(all_lit)) if all_lit.size else max(reading.amplitude, 0.1)
    E = np.full((ROWS, COLS, DOTS_Y), fallback, np.float32)
    for r in range(ROWS):
        lit = [c for c in range(COLS) if T[r, c].any()]
        for c in range(COLS):
            nb = [(r, cc) for cc in [x for x in lit if x < c][-2:] + [x for x in lit if x > c][:2]]
            if len(nb) < 2:
                nb += [(1 - r, cc) for cc in range(max(0, c - 2), min(COLS, c + 3))
                       if T[1 - r, cc].any() and (1 - r, cc) not in nb]
            if not nb:
                continue
            vals = np.concatenate([L[rr, cc][T[rr, cc]] for rr, cc in nb])
            healthy = vals > 0.5 * np.median(vals)          # ignore defective neighbour dots
            base = float(np.median(vals[healthy])) if healthy.any() else fallback
            for j in range(DOTS_Y):
                vj = np.concatenate([L[rr, cc, j][T[rr, cc, j]] for rr, cc in nb])
                vj = vj[vj > 0.5 * base]
                E[r, c, j] = float(np.median(vj)) if vj.size >= 2 else base
    return np.maximum(E, 0.03)


def _lit_neighbours(T):
    """Number of lit side neighbours (left, right, above, below; inside the same
    glyph) of every dot.  Corner neighbours are further away and add little light."""
    p = np.pad(T.astype(np.int8), [(0, 0)] * (T.ndim - 2) + [(1, 1), (1, 1)])
    n = np.zeros(T.shape, np.int8)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        n += p[..., 1 + dy:1 + dy + T.shape[-2], 1 + dx:1 + dx + T.shape[-1]]
    return n


def isolation_factors(T, ratio):
    """Blur makes a lone lit dot look fainter than a dot inside a stroke, and the
    lower the camera resolution the stronger the effect.  Measure it on this photo:
    median brightness ratio of lit dots with 0 or 1 lit side neighbours relative
    to dots with 2 or more.  Returns (ROWS, COLS, 8, 5) factors in [0.5, 1]."""
    nb = np.minimum(_lit_neighbours(T), 2)
    F = np.ones(T.shape, np.float32)
    full = ratio[T & (nb == 2)]
    if full.size < 20:
        return F
    ref = float(np.median(full))
    for k in range(2):
        sel = T & (nb == k)
        if sel.sum() >= 6 and ref > 0:
            F[sel] = float(np.clip(np.median(ratio[sel]) / ref, 0.5, 1.0))
    return F


def check_screen(plan, screen, reading, match, dot_px=None):
    """dot_px: size of one LCD dot in camera pixels (relaxes the half-glowing
    limit on low-resolution photos)."""
    q = plan.quality
    weak_lim = q.low_res_weak if dot_px and dot_px < q.low_res_dot_px else q.weak
    T, known = _templates(screen)
    E = expected_levels(T, reading)
    chk = ScreenCheck(screen.id, match)
    lit = np.concatenate([reading.cell(r, c).levels[T[r, c]] for r in range(ROWS) for c in range(COLS)]) \
        if T.any() else np.zeros(0)
    chk.lit_contrast = float(np.median(lit)) if lit.size else 0.0
    L = np.stack([np.stack([reading.cell(r, c).levels for c in range(COLS)]) for r in range(ROWS)])
    RATIO = L / E[..., None]
    RATIO = np.where(T, RATIO / isolation_factors(T, RATIO), RATIO)

    for r in range(ROWS):
        for c in range(COLS):
            exp = screen.expected(r, c)
            if exp == WILDCARD:
                continue
            cell = reading.cell(r, c)
            if not known[r, c]:                   # character not in the font table
                if cell.char != exp:
                    chk.issues.append(CellIssue(r, c, exp, cell.char, cell.distance, 0, 0, 0, "wrong_char"))
                continue
            ref = T[r, c]
            ratio = RATIO[r, c]
            miss = ref & (ratio < q.missing)
            weak = ref & (ratio >= q.missing) & (ratio < weak_lim)
            extra = ~ref & (ratio > q.extra)
            dark = ratio > q.dark_spot
            if dark.sum() >= q.dark_spot_dots:
                chk.issues.append(CellIssue(r, c, exp, cell.char, cell.distance, int(miss.sum()), int(weak.sum()),
                                            int((extra & ~dark).sum()), "dot_defect",
                                            {k: [tuple(map(int, p)) for p in np.argwhere(m)] for k, m in
                                             (("missing", miss), ("weak", weak), ("extra", extra & ~dark),
                                              ("dark", dark)) if m.any()},
                                            dark_dots=int(dark.sum())))
                continue
            # share of dots that clearly agree with the glyph; blur leaves dark dots next
            # to lit ones half-way, which makes a photo unreadable rather than failed
            decisive = float(((ref & (ratio >= q.missing)) | (~ref & (ratio < q.missing))).mean())
            if not (miss.any() or weak.any() or extra.any()) and decisive >= DECISIVE_FRACTION:
                continue
            dots = {k: [tuple(map(int, p)) for p in np.argwhere(m)] for k, m in
                    (("missing", miss), ("weak", weak), ("extra", extra)) if m.any()}
            own_dec = 0.0
            if cell.char not in ("?", exp):
                own = font.render(cell.char).astype(bool)
                own_dec = float(((own & (ratio >= q.missing)) | (~own & (ratio < q.missing))).mean())
            if cell.char == exp:
                kind = "dot_defect" if dots else "unreadable"
            elif ref.any() and miss.sum() == ref.sum() and not extra.any():
                kind = "char_missing"
            elif own_dec >= DECISIVE_FRACTION and own_dec > decisive:
                kind = "wrong_char"               # crisp match to a different glyph
            elif dots and (decisive >= DECISIVE_FRACTION or not ref.any()):
                kind = "dot_defect"               # expected glyph with a few bad dots
            else:
                kind = "unreadable"
            chk.issues.append(CellIssue(r, c, exp, cell.char, cell.distance, int(miss.sum()),
                                        int(weak.sum()), int(extra.sum()), kind, dots))
    return chk


DECISIVE_FRACTION = 0.80


def led_positions(specs):
    """'top' / 'bottom' (by height on the board) when there are two LEDs, else ''."""
    if len(specs) != 2:
        return {sp.key: "" for sp in specs}
    hi, lo = sorted(specs, key=lambda sp: sp.y)
    return {hi.key: "top", lo.key: "bottom"}


def led_issues(screen, led_readings, plan):
    """List of (severity, message) for the indicator LEDs.

    Each LED is read at its own place on the board, so a lit LED must also show its own
    colour there: red on top, green below.  Two LEDs showing each other's colour are
    reported as swapped."""
    out = []
    spec_by_key = {s.key: s for s in plan.leds}
    pos = led_positions(plan.leds)
    wrong, no_colour = [], False
    for rd in led_readings:
        want = str(screen.leds.get(rd.key, "ANY")).upper()
        if want == "ANY":
            continue
        sp = spec_by_key[rd.key]
        name, where = rd.name, ""
        if pos.get(rd.key):
            name = f"{name[:-1]}, {pos[rd.key]})" if name.endswith(")") else f"{name} ({pos[rd.key]})"
        if rd.state == NOT_VISIBLE:
            out.append(("RETAKE", f"{name}: not in the photo, cannot verify (expected {want})"))
        elif rd.state != want:
            out.append(("FAIL", f"{name}: is {rd.state}, expected {want}"))
        elif rd.state == "ON" and sp.colour != "any":
            if rd.colour == "":
                no_colour = True
            elif rd.colour == "unclear":
                out.append(("FAIL", f"{name}: lit but the colour is not clearly {sp.colour}"))
            elif rd.colour != sp.colour:
                wrong.append((rd, sp, name))
    expected = {sp.colour for _, sp, _ in wrong}
    if len(wrong) >= 2 and {rd.colour for rd, _, _ in wrong} == expected:
        seen = ", ".join(f"{pos.get(rd.key) or rd.name} LED glows {rd.colour}" for rd, _, _ in wrong)
        want = ", ".join(f"{sp.colour} {pos.get(sp.key) or 'at ' + sp.name}".replace("top", "on top")
                         .replace("bottom", "below") for _, sp, _ in wrong)
        out.append(("FAIL", f"LEDs swapped: {seen} (expected {want})"))
    else:
        for rd, sp, name in wrong:
            out.append(("FAIL", f"{name}: glows {rd.colour}, expected {sp.colour}"))
    if no_colour:
        out.append(("RETAKE", "photo is black & white: the LED colours cannot be checked (red on top, green "
                              "below). Turn the camera saturation up and retake"))
    return out


def sequence_verdict(plan, results):
    """Combine results of several photos (one board) into a per-screen and board verdict."""
    per_screen = {}
    for s in plan.screens:
        rs = [r for r in results if r.screen_id == s.id]
        if not rs:
            per_screen[s.id] = "NOT_TESTED"
        elif any(r.verdict == "PASS" for r in rs):
            per_screen[s.id] = "PASS"
        elif any(r.verdict == "FAIL" for r in rs):
            per_screen[s.id] = "FAIL"
        else:
            per_screen[s.id] = "RETAKE"
    vals = list(per_screen.values())
    if all(v == "PASS" for v in vals):
        board = "PASS"
    elif "FAIL" in vals:
        board = "FAIL"
    else:
        board = "INCOMPLETE"
    return board, per_screen


def dots_to_text(bits):
    return "\n".join("".join("#" if b else "." for b in row) for row in np.asarray(bits))

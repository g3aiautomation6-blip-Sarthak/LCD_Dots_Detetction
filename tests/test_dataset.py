"""Regression + fault-injection tests on the sample photos.

Run:  python -m pytest tests -q      (or simply: python tests/test_dataset.py)
"""

import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from display_tester import font  # noqa: E402
from display_tester.grid import fit_lattice  # noqa: E402
from display_tester.inspector import inspect_image  # noqa: E402
from display_tester.locate import contrast_map, locate_lcd  # noqa: E402
from display_tester.plan import TestPlan, sequence_verdict  # noqa: E402

DATA = ROOT / "Images_dataset"
PLAN = TestPlan.load()
B = font.FULL_BLOCK

# ground truth for the sample photos (read by eye)
EXPECTED = {
    "1796277486255": ("dots", "PASS", [B * 16, B * 16]),
    "1796277486259": ("dots", "PASS", [B * 16, B * 16]),
    "1796277486265": ("dots", "PASS", [B * 16, B * 16]),
    "1796277486270": ("leds", "PASS", ["ERROR LED :     ", "GRID LED  :     "]),
    # both keys pressed: the firmware shows 'P' in column 15 of each line
    "keys_press_P": ("keys", "PASS", ["PRESS KEY1 :  P ", "PRESS KEY2 :  P "]),
    # the firmware writes ...78 0 9 12345 (9 and 0 swapped) - that is the expected text
    "1796277486284": ("alnum", "PASS", ["ABCDEFGHIJKLMNOP", "0123456780912345"]),
    # motion-blurred (double image) photo: the second, template-guided pass still reads it
    "1796277486289": ("alnum", "PASS", ["ABCDEFGHIJKLMNOP", "0123456780912345"]),
}


@lru_cache(maxsize=None)
def load(stem):
    img = cv2.imread(str(DATA / f"{stem}.jpg"))
    assert img is not None, stem
    return img


@lru_cache(maxsize=None)
def result(stem):
    return inspect_image(load(stem), PLAN, source=stem)


def test_sample_photos():
    for stem, (screen, verdict, lines) in EXPECTED.items():
        r = result(stem)
        assert r.screen_id == screen, (stem, r.screen_id)
        assert r.verdict == verdict, (stem, r.verdict, r.reasons)
        if lines:
            assert r.lines == lines, (stem, r.lines)


def test_wrong_characters_are_pinpointed():
    # judge the alnum photo against the 'textbook' digit string: exactly the two
    # swapped cells must be reported as wrong characters
    import copy
    plan = copy.deepcopy(PLAN)
    scr = plan.screen("alnum")
    scr.lines = [scr.lines[0], "0123456789012345"]
    r = inspect_image(load("1796277486284"), plan, source="alnum-vs-textbook")
    assert r.verdict == "FAIL"
    bad = {(i.row, i.col, i.expected, i.got, i.kind) for i in r.cell_issues}
    assert bad == {(1, 9, "9", "0", "wrong_char"), (1, 10, "0", "9", "wrong_char")}, bad


def test_leds():
    on = {l["key"]: l["state"] for l in result("1796277486270").leds}
    off = {l["key"]: l["state"] for l in result("1796277486255").leds}
    assert on == {"red": "ON", "green": "ON"}
    colours = {l["key"]: l["colour"] for l in result("1796277486270").leds}
    assert colours == {"red": "red", "green": "green"}, colours
    assert off == {"red": "OFF", "green": "OFF"}
    cut = {l["key"]: l["state"] for l in result("1796277486284").leds}
    assert cut == {"red": "NOT_VISIBLE", "green": "NOT_VISIBLE"}


SPOT_PHOTOS = sorted((DATA / "blank_spots").glob("spot_*.jpg"))


def _clean_glass():
    """spot_1 with its black spot painted out: the same glass without the defect."""
    img = cv2.imread(str(SPOT_PHOTOS[0]))
    r = inspect_image(img, PLAN, source="spot_1")
    s = r.spots[0]
    pt = r._window.to_source([[s["x"], s["y"]]])[0]
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(mask, (int(pt[0]), int(pt[1])), 9, 255, -1)
    return cv2.inpaint(img, mask, 7, cv2.INPAINT_TELEA)


def test_board_sequence_verdict():
    results = [result(s) for s in EXPECTED] + [inspect_image(_clean_glass(), PLAN, source="clean-glass")]
    board, per_screen = sequence_verdict(PLAN, results)
    assert per_screen == {"spots": "PASS", "dots": "PASS", "alnum": "PASS", "keys": "PASS", "leds": "PASS"}
    assert board == "PASS"


def test_black_spot_on_unlit_glass_detected():
    assert len(SPOT_PHOTOS) == 4
    for p in SPOT_PHOTOS:
        r = inspect_image(cv2.imread(str(p)), PLAN, source=p.name)     # auto: recognised as the screen-off step
        assert r.screen_id == "spots" and r.verdict == "FAIL", (p.name, r.screen_id, r.verdict, r.reasons)
        assert len(r.spots) == 1 and r.spots[0]["where"] == "left of row 1", (p.name, r.spots)


def test_clean_unlit_glass_passes():
    r = inspect_image(_clean_glass(), PLAN, source="clean-glass", screen_id="spots")
    assert r.verdict == "PASS", r.reasons


def test_display_on_during_spot_check_is_retake():
    r = inspect_image(load("1796277486255"), PLAN, source="lit-on-spot-step", screen_id="spots")
    assert r.verdict == "RETAKE", (r.verdict, r.reasons)


# ---------------------------------------------------------------- fault injection

def _paint_dots(img, cells_dots):
    """Erase the given (row, col, j, i) dots in the source photo with backlight colour."""
    out = img.copy()
    win = locate_lcd(out)
    lat = fit_lattice(contrast_map(win.warped))
    C = lat.dot_centres()
    dx, _ = lat.dot_pitch
    for r, c, j, i in cells_dots:
        x, y = C[r, c, j, i]
        # backlight colour sampled from the gap left of the cell
        gx, gy = lat.cell_quad(c, r)[0] - np.array([dx * 0.5, -dx * 2])
        colour = win.warped[int(gy), int(gx)].tolist()
        pts = np.array([[x - dx * 0.55, y - dx * 0.6], [x + dx * 0.55, y - dx * 0.6],
                        [x + dx * 0.55, y + dx * 0.6], [x - dx * 0.55, y + dx * 0.6]], np.float32)
        src = win.to_source(pts).astype(np.int32)
        cv2.fillConvexPoly(out, src, colour)
    return out


def test_dead_pixels_detected():
    img = _paint_dots(load("1796277486255"), [(0, 3, 2, 2), (1, 12, 5, 1), (1, 12, 5, 2)])
    r = inspect_image(img, PLAN, source="dead-pixels")
    assert r.screen_id == "dots"
    assert r.verdict == "FAIL", r.reasons
    hit = {(i.row, i.col): i.missing_dots for i in r.cell_issues}
    assert hit == {(0, 3): 1, (1, 12): 2}, hit


def test_missing_character_segment_detected():
    # remove the middle bar of the 'E' in "ERROR" -> it becomes something else / defect
    img = _paint_dots(load("1796277486270"), [(0, 0, 3, 1), (0, 0, 3, 2), (0, 0, 3, 3)])
    r = inspect_image(img, PLAN, source="broken-E")
    assert r.verdict == "FAIL", r.reasons
    assert any(i.row == 0 and i.col == 0 for i in r.cell_issues)


def test_led_stuck_off_detected():
    img = load("1796277486270").copy()
    led = next(l for l in result("1796277486270").leds if l["key"] == "red")
    cx, cy = map(int, led["centre"])
    cv2.circle(img, (cx, cy), int(led["radius"] * 2.2), (25, 20, 70), -1)   # dark, unlit red lens
    r = inspect_image(img, PLAN, source="red-off")
    assert r.verdict == "FAIL"
    assert any("red" in m and "OFF" in m for m in r.reasons), r.reasons


def _led_patch(led, r):
    cx, cy = int(led["centre"][0]), int(led["centre"][1])
    return (slice(cy - r, cy + r), slice(cx - r, cx + r))


def _led_photo(change):
    """LED-screen photo with the area around the LEDs changed: 'swap' exchanges the two LEDs,
    'both_red' puts the red LED in the green LED's place as well."""
    img = load("1796277486270").copy()
    leds = {l["key"]: l for l in result("1796277486270").leds}
    r = int(2.0 * max(leds["red"]["radius"], leds["green"]["radius"]))
    red, green = _led_patch(leds["red"], r), _led_patch(leds["green"], r)
    r_img, g_img = img[red].copy(), img[green].copy()
    img[green] = r_img
    if change == "swap":
        img[red] = g_img
    return img


def test_leds_swapped_detected():
    r = inspect_image(_led_photo("swap"), PLAN, source="leds-swapped")
    assert r.verdict == "FAIL", r.reasons
    seen = {l["key"]: (l["state"], l["colour"]) for l in r.leds}
    assert seen == {"red": ("ON", "green"), "green": ("ON", "red")}, seen
    assert any(m.startswith("LEDs swapped: top LED glows green") for m in r.reasons), r.reasons


def test_wrong_led_colour_detected():
    r = inspect_image(_led_photo("both_red"), PLAN, source="both-red")
    assert r.verdict == "FAIL", r.reasons
    assert any("bottom" in m and "glows red, expected green" in m for m in r.reasons), r.reasons
    assert not any("swapped" in m for m in r.reasons), r.reasons


def test_led_colours_need_a_colour_photo():
    grey = cv2.cvtColor(cv2.cvtColor(load("1796277486270"), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    r = inspect_image(grey, PLAN, source="leds-grey")
    assert r.verdict == "RETAKE", (r.verdict, r.reasons)
    assert any("black & white" in m for m in r.reasons), r.reasons


def _dim_dots(img, cells_dots, keep=0.45):
    """Make dots 'half glowing': blend them toward the backlight colour."""
    out = img.copy()
    win = locate_lcd(out)
    lat = fit_lattice(contrast_map(win.warped))
    C = lat.dot_centres()
    dx, _ = lat.dot_pitch
    for r, c, j, i in cells_dots:
        x, y = C[r, c, j, i]
        gx, gy = lat.cell_quad(c, r)[0] - np.array([dx * 0.5, -dx * 2])
        bg = np.array(win.warped[int(gy), int(gx)], np.float32)
        pts = np.array([[x - dx * 0.45, y - dx * 0.5], [x + dx * 0.45, y - dx * 0.5],
                        [x + dx * 0.45, y + dx * 0.5], [x - dx * 0.45, y + dx * 0.5]], np.float32)
        src = win.to_source(pts).astype(np.int32)
        m = np.zeros(out.shape[:2], np.uint8)
        cv2.fillConvexPoly(m, src, 1)
        sel = m.astype(bool)
        out[sel] = (out[sel].astype(np.float32) * keep + bg * (1 - keep)).astype(np.uint8)
    return out


def test_half_glowing_cell_detected():
    # a whole block at ~45 % brightness: a uniformly dim cell must be judged against
    # its neighbours, not against itself
    dots = [(0, 7, j, i) for j in range(8) for i in range(5)]
    r = inspect_image(_dim_dots(load("1796277486255"), dots, keep=0.4), PLAN, source="dim-cell")
    assert r.verdict == "FAIL", r.reasons
    cells = {(i.row, i.col) for i in r.cell_issues}
    assert (0, 7) in cells and len(cells) == 1, cells


def test_extra_dot_detected():
    # light a dot in the blank cell between "PRESS KEY1 :" and the 'P' (row 1, col 14)
    img = load("keys_press_P").copy()
    win = locate_lcd(img)
    lat = fit_lattice(contrast_map(win.warped))
    x, y = lat.dot_centres()[0, 13, 3, 2]
    dx, _ = lat.dot_pitch
    pts = np.array([[x - dx * .42, y - dx * .48], [x + dx * .42, y - dx * .48],
                    [x + dx * .42, y + dx * .48], [x - dx * .42, y + dx * .48]], np.float32)
    lit = win.warped[int(lat.dot_centres()[0, 0, 0, 0][1]), int(lat.dot_centres()[0, 0, 0, 0][0])].tolist()
    cv2.fillConvexPoly(img, win.to_source(pts).astype(np.int32), lit)
    r = inspect_image(img, PLAN, source="extra-dot")
    assert r.verdict == "FAIL", r.reasons
    assert any(i.row == 0 and i.col == 13 and i.extra_dots >= 1 for i in r.cell_issues), r.reasons


def test_dark_spot_detected():
    # a black blob (dirt / LCD damage) over part of a full block: the covered dots look
    # "extra dark", which must not pass as "glowing"
    img = load("1796277486255").copy()
    win = locate_lcd(img)
    lat = fit_lattice(contrast_map(win.warped))
    x, y = lat.dot_centres()[1, 7, 3, 2]
    dx, _ = lat.dot_pitch
    blob = win.to_source(np.array([[x + dx * 1.6 * np.cos(a), y + dx * 1.8 * np.sin(a)]
                                   for a in np.linspace(0, 2 * np.pi, 24)], np.float32))
    cv2.fillPoly(img, [blob.astype(np.int32)], (15, 15, 15))
    r = inspect_image(img, PLAN, source="dark-spot")
    assert r.verdict == "FAIL", r.reasons
    hit = {(i.row, i.col) for i in r.cell_issues if i.dark_dots}
    assert hit == {(1, 7)}, (hit, r.reasons)


def test_key_not_pressed_detected():
    # the keys screen without the 'P' (key not registered) must fail at column 15 of both lines
    img = cv2.imread(str(ROOT / "tests" / "fixtures" / "keys_without_P.jpg"))
    r = inspect_image(img, PLAN, source="keys-without-P")
    assert r.screen_id == "keys" and r.verdict == "FAIL", (r.screen_id, r.verdict, r.reasons)
    bad = {(i.row, i.col, i.kind) for i in r.cell_issues}
    assert bad == {(0, 14, "char_missing"), (1, 14, "char_missing")}, bad


def test_no_display():
    r = inspect_image(np.zeros((900, 1200, 3), np.uint8), PLAN, source="black")
    assert r.verdict == "RETAKE"


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL  {name}: {e}")
    sys.exit(1 if failed else 0)

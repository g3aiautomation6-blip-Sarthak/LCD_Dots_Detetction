# Display board functional tester (CREST-03-OPT3-DISP-SC02C)

Camera-based end-of-line test for the 16x2 LCD display board. Take a photo of the board
while its self-test runs. The tool then:

1. **finds the back-lit LCD** and straightens it, whatever angle the photo was taken from,
2. **fits the 16 × 2 × (5 × 8) dot grid** and reads **every single dot** as lit or dark,
3. **decodes each character** against the HD44780 ROM font (A00),
4. **checks the two indicator LEDs** (LED2 red DC-BUS / ERROR, LED1 green +5V / GRID),
5. **identifies which test screen** is showing and compares it with the test plan,
6. reports **PASS / FAIL / RETAKE** with the exact cell, dot or LED at fault, and an
   overall board verdict once every screen has been seen.

The screens are listed in self-test order:

| Screen | Board shows | What is checked |
|---|---|---|
| `spots` | display **switched OFF** (no backlight, no characters) | no black spot anywhere on the glass (ink, dirt under the polariser, pressure mark); each spot is ringed and its position given, e.g. `left of row 1` or `at row 2 col 5` |
| `dots` | all 32 cells full block | every one of the 1280 dots glows |
| `alnum` | `ABCDEFGHIJKLMNOP` / `0123456780912345` | every character and every dot |
| `keys` | `PRESS KEY1 :  P` / `PRESS KEY2 :  P` (both keys pressed) | the text, the `P` in column 15 of both lines (missing `P` = key not registered → FAIL), and the rest of the line must stay dark |
| `leds` | `ERROR LED :` / `GRID LED  :` | the text; both LEDs **ON** with the right colour in the right place: **red on top, green below**. A swapped, wrong-colour or unlit LED gives FAIL; a black & white photo gives RETAKE (colour cannot be checked) |

Every image is also checked for:

* **backlight too dim:** median grey level of the glass below 100
* **characters too faint:** median dot contrast below 0.08
* **per dot:**
  * not glowing: below 30 % of expected contrast
  * half glowing: below 50 %
  * extra dot lit: above 60 % where the dot should be dark
* **character missing / wrong character**

Expected contrast comes from the healthy neighbouring cells at the same dot row. A cell that is
uniformly dim is therefore still caught.

## Install

```
pip install -r requirements.txt
```

You need Python 3.9+. The dependencies are OpenCV, NumPy and Flask (Flask is only for the web app). There is no ML model and no training.

## Ready-to-run program (Windows PC and Raspberry Pi)

The tester can be packaged as one program, `DisplayTester`, that needs no Python on the test
station. A build only runs on the kind of computer it was made on, so build it once on each:

| | Build (once) | Result |
|---|---|---|
| Windows PC | double-click `build_windows.bat` | `dist\DisplayTester\DisplayTester.exe` |
| Raspberry Pi (64-bit Raspberry Pi OS) | `chmod +x build_pi.sh && ./build_pi.sh` on the Pi | `dist/DisplayTester/DisplayTester` |

Copy the whole `dist/DisplayTester` folder to the station. Then:

```
DisplayTester                      web app, opens the browser
DisplayTester --no-browser         web app only (headless Pi: open http://<pi-ip>:5000 from another computer)
DisplayTester inspect <photos>     command-line inspection (same options as inspect_board.py)
DisplayTester camera [--list]      camera setup with live preview
```

On first start the program creates `config/test_plan.json` next to itself; edit that copy to
change limits or screens. Boards tested in the web app are saved in `runs/` beside the program.

Camera setup keys (both systems): `A` auto exposure on/off, `[` `]` exposure down/up, `P` save
photo, `Q` quit, and on Windows `S` opens the driver dialog. On the Pi, other camera settings
are also available with `v4l2-ctl -d /dev/video0 --list-ctrls`.

From source on the Pi, without building: `python3 -m venv .venv && .venv/bin/pip install -r
requirements.txt`, then `./start_tester.sh`.

## Web app: test one board from 5 photos

```
start_tester.bat                 (double-click)   or   python webapp/app.py
```

This opens **http://localhost:5000**. To use a phone on the same Wi-Fi, open the address the
server prints, e.g. `http://192.168.1.20:5000`.

1. Type the board serial number (optional).
2. Give the 5 photos (the first with the display switched off), in any of these ways:
   * **Capture set with camera:** live camera preview. Press the shutter or Space for each
     step; it moves on to the next step by itself and closes after the last.
   * **Camera / Upload** on a single step.
   * **Upload all photos** at once. Each photo is recognised and put into the right step.
   * Drag and drop files onto a step.
3. Each photo is inspected as soon as it arrives (about 3–5 s). The step shows
   PASS / FAIL / RETAKE, what the LCD reads, the LED states, the findings, and the annotated
   image (click it to zoom).
4. The banner shows the **BOARD PASS / FAIL** verdict once all 4 steps are done. **Report**
   opens the full HTML report.

**+ New board** starts the next board. **Recent boards** lists earlier boards; each one can be
reopened or its report viewed. Each board is saved in `runs/<time>/`, with the original photos,
the annotated images, `index.html`, `results.json`, `results.csv` and `summary.json`.

A photo placed on the wrong step (e.g. the keys screen on the dots step) gives RETAKE with a
message naming the screen it actually shows.

**Live camera on a phone:** browsers allow the live preview only on `localhost` or HTTPS.
Over plain `http://<pc-ip>` the Camera button opens the phone's own camera app instead, and the
photo is inspected the same way. For the live preview on a phone, run:

```
pip install cryptography
python webapp/app.py --https
```

Then open `https://<pc-ip>:5000` and accept the self-signed certificate warning.

## Camera setup (once per camera)

```
python camera_settings.py            # driver settings dialog + live preview
python camera_settings.py --list     # which camera numbers give a picture
```

Turn auto exposure off and lower the exposure until the preview says "LCD exposure OK"; set the
focus by hand. With auto exposure the bright LCD turns plain white and no dots can be seen.
P saves a photo into `reference images`.

Full documentation is in `docs/`: `Display_Tester_Detection_Logic.docx` (how faults are detected) and
`Display_Tester_Project_Documentation.docx` (technology, architecture, how it was built).

## Command line

```
python inspect_board.py Images_dataset            # every photo in a folder = one board
python inspect_board.py a.jpg b.jpg -o out        # chosen photos, report in ./out
python inspect_board.py --camera 0                # live camera: SPACE inspects a frame, R resets, Q finishes
python inspect_board.py img.jpg --screen KEY_TEST # force the expected screen
python inspect_board.py Images_dataset --no-report
```

Output (default `results/`):

* `index.html` – the report: board verdict, a per-screen table, and one card per photo
* `annotated/*.jpg` – a verdict banner, the straightened LCD with cells outlined (green ok,
  red fault, orange unreadable, grey wildcard), the photo with LED states, and the reasons
* `results.json`, `results.csv` – for MES / traceability

Exit code: `0` PASS, `1` FAIL, `2` RETAKE / INCOMPLETE, `3` usage error. A test station
script can act on it directly.

## Result on the sample photos

```
PASS  1796277486255.jpg  dots    PASS  1796277486259.jpg  dots    PASS  1796277486265.jpg  dots
PASS  1796277486270.jpg  leds    (red=ON, green=ON)
PASS  keys_press_P.jpg   keys    (both keys pressed: P P)
PASS  1796277486284.jpg  alnum
PASS  1796277486289.jpg  alnum   (motion-blurred photo, still read correctly)
Screens: dots=PASS  alnum=PASS  keys=PASS  leds=PASS      BOARD VERDICT: PASS
```

`alnum` line 2 is `0123456780912345` because that is what the current firmware writes (the
9 and 0 are swapped). If the firmware gets fixed, change that line in `config/test_plan.json`.
Checked against `0123456789012345` instead, the tool fails exactly at row 2, columns 10 and 11.
That case is in the tests.

## Test plan – `config/test_plan.json`

* `lines`: the two expected 16-character lines. `*` means any character and `#` means the
  full block (0xFF).
* `leds`: per screen, `ON`, `OFF` or `ANY`.
* LED positions are in straightened-LCD coordinates (window = 1600 × 340). They follow the
  board, so moving the camera needs no re-teaching.
* To add a screen, add an entry. The tool picks whichever screen matches best (at least
  50 % of the fixed cells).

## How it works

| Module | Job |
|---|---|
| `locate.py` | Otsu on brightness → largest LCD-shaped bright quad → perspective warp to 1600 × 340 |
| `grid.py` | fits the dot lattice in three stages: a global affine search, then per-row refinement, then per-cell sub-dot offsets. It scores contrast on dot centres minus contrast in the gaps between cells, which are never lit. The search window is under half a cell, so a column can never slip. Once the screen is identified, a second pass aligns each cell to its expected glyph (shift of at most half a dot, so one glyph cannot be turned into another), and the cells are read again. |
| `reader.py` | each dot's contrast is measured against backlight interpolated from the gaps on all four sides of its cell, which cancels uneven backlight and glare. A per-cell decision follows: blank, all lit, or Otsu split. Then nearest glyph by Hamming distance. |
| `font.py` | HD44780 A00 5 × 8 glyphs (ASCII + full block) |
| `leds.py` | share of saturated pixels in the LED disc → ON/OFF, glow colour read as red / green / unclear (swap detection), NOT_VISIBLE if out of frame |
| `plan.py` | screen identification. Each dot is graded against the expected contrast from healthy neighbouring cells at the same dot row: not glowing, half glowing or extra lit. |
| `inspector.py` | ties it together and sets the verdict. Three or more unreadable cells → RETAKE, never a false FAIL from a bad photo. |
| `report.py` | annotated image, HTML, JSON, CSV |

## Tests

```
python tests/test_dataset.py        # or: python -m pytest tests -q
```

The tests cover two things:

* **Regression on all 7 sample photos:** exact text, screen, verdict and LED states.
* **Fault injection into real photos:**
  * dead pixels painted into the dots image are found at the exact cell and dot count
  * a whole cell at 40 % brightness is caught as half glowing
  * an extra lit dot in the blank area is caught
  * a broken character segment is caught
  * the two cells that differ from the textbook digit string are pinpointed
  * a red LED forced off gives FAIL
  * swapped LEDs (green on top, red below) and a red LED in the green place give FAIL
  * a black & white LED photo gives RETAKE
  * a blank frame gives RETAKE

## Relation to `lcd_inspect.py`

`lcd_inspect.py` (and `LCD_inspection_results/`) is the earlier prototype. This project uses the
same screens, defect classes (not glowing / half glowing / extra / character missing),
backlight and contrast checks, and LED rule. On top of that it adds:

* automatic screen recognition by actually reading the characters
* LED positions that follow the board
* a RETAKE verdict for unusable photos instead of a false FAIL
* a configurable test plan
* a board-level verdict, an HTML report, a live camera mode, and tests
* no SciPy dependency

## Production notes

* Mount the camera in a fixed fixture, square to the board, with no direct reflections on
  the glass. Avoid motion blur: use a short exposure or a stand.
* Keep both LEDs in the frame. Two of the samples cut them off, so their LED state is
  reported as `NOT_VISIBLE`.
* Each photo takes about 2.5 s on a laptop CPU.

"""Camera setup with a live preview: set exposure and focus once per camera for the tester.
Works on Windows and on Linux / Raspberry Pi.

    python camera_settings.py            # camera 0
    python camera_settings.py 1          # another camera
    python camera_settings.py --list     # show which camera numbers give a picture

Keys in the preview window:
    A      auto exposure off / on
    [  ]   exposure down / up (turns auto exposure off)
    S      Windows: open the camera driver's settings dialog (focus, contrast, saturation ...)
    P      save a photo into "reference images"
    Q      quit

The preview shows how much of the LCD is pure white.  Lower the exposure until the
dots are clearly visible and the badge says "LCD exposure OK".
On Linux, other camera settings can also be changed with:  v4l2-ctl -d /dev/video0 --list-ctrls
"""

import os
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from display_tester import paths  # noqa: E402
from display_tester.locate import LcdNotFound, locate_lcd  # noqa: E402

WINDOWS = sys.platform == "win32"
# DirectShow on Windows (needed for the driver dialog), V4L2 on Linux / Raspberry Pi
BACKEND = cv2.CAP_DSHOW if WINDOWS else (cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY)
# value of CAP_PROP_AUTO_EXPOSURE for manual / auto exposure differs per backend
AE_MANUAL, AE_AUTO = (0.25, 0.75) if WINDOWS else (1, 3)


def set_auto_exposure(cap, on):
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, AE_AUTO if on else AE_MANUAL)


def step_exposure(cap, up):
    """DirectShow exposure is log2(seconds) (e.g. -6 = 1/64 s): step by 1.  V4L2 exposure is in
    units of 100 us: step by a factor 1.4."""
    set_auto_exposure(cap, False)
    e = cap.get(cv2.CAP_PROP_EXPOSURE)
    new = e + (1 if up else -1) if WINDOWS else max(1.0, round(e * (1.4 if up else 1 / 1.4)))
    cap.set(cv2.CAP_PROP_EXPOSURE, new)
    return cap.get(cv2.CAP_PROP_EXPOSURE)


def open_camera(index, width=1920, height=1080):
    """Open a camera in MJPG mode (full frame rate at 1080p).  The size must be set BEFORE
    the MJPG format: in the other order the C930e delivers only black frames on Windows."""
    print(f"opening camera {index} ...", flush=True)
    done = threading.Event()

    def watchdog():                                    # a stuck camera driver blocks forever
        if not done.wait(20):
            print(f"\ncamera {index} is not responding (driver stuck or camera used by another program).\n"
                  "Close other camera programs, unplug the camera, plug it back in, and try again.", flush=True)
            os._exit(2)

    threading.Thread(target=watchdog, daemon=True).start()
    cap = cv2.VideoCapture(index, BACKEND)
    if not cap.isOpened():
        done.set()
        return None, None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    frame = None
    for _ in range(40):                                # the first frames are often empty
        ok, f = cap.read()
        if ok and f is not None:
            frame = f
            if f.mean() > 3:
                break
    done.set()
    return cap, frame


def list_cameras():
    print("camera  resolution   picture")
    for i in range(5):
        cap, f = open_camera(i)
        if cap is None:
            continue
        if f is None:
            print(f"  {i}     -            no frames")
        else:
            state = "OK" if f.mean() > 3 else "BLACK (in use by another app?)"
            print(f"  {i}     {f.shape[1]}x{f.shape[0]:<6} {state}  (mean level {f.mean():.0f})")
        cap.release()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--list" in argv:
        list_cameras()
        return 0
    index = int(argv[0]) if argv else 0
    cap, first = open_camera(index)
    if cap is None:
        print(f"camera {index} could not be opened. Run:  camera_settings --list")
        return 1
    if first is None or first.mean() <= 3:
        print(f"camera {index} gives black frames. Close the web tester / other camera programs "
              "(only one program can use the camera), or try another number:  camera_settings --list")
    else:
        print(f"camera {index}: {first.shape[1]}x{first.shape[0]}")
    if WINDOWS:
        print("opening the camera settings dialog (it may appear behind other windows) ...", flush=True)
        cap.set(cv2.CAP_PROP_SETTINGS, 1)              # opens the driver settings dialog
    out_dir = paths.REFERENCE_IMAGES
    print("A = auto exposure on/off   [ ] = exposure down/up   P = save photo   Q = quit"
          + ("   S = settings dialog" if WINDOWS else ""))
    auto_on = True

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("no frame from camera (unplugged, or taken by another program)")
            break
        view = frame.copy()
        h, w = frame.shape[:2]
        try:
            win = locate_lcd(frame)
            grey = cv2.cvtColor(win.warped, cv2.COLOR_BGR2GRAY)
            white = float((grey >= 250).mean() * 100)
            cv2.polylines(view, [win.quad.astype(np.int32)], True, (0, 255, 255), 2)
            if white > 5:
                msg, col = f"LCD {white:.0f}% pure white: LOWER the exposure", (0, 0, 255)
            elif float(np.median(grey)) > 215:
                msg, col = "LCD too bright, dots faint: LOWER the exposure", (0, 0, 255)
            elif float(np.median(grey)) < 100:
                msg, col = "LCD too dark: raise the exposure a little", (0, 165, 255)
            else:
                msg, col = f"LCD exposure OK ({white:.0f}% white)", (0, 200, 0)
            lcd = cv2.resize(win.warped, (w // 2, w // 2 * 340 // 1600))
            view[h - lcd.shape[0]:h, w - lcd.shape[1]:w] = lcd       # zoomed LCD, bottom right
        except LcdNotFound as e:
            if frame.mean() <= 3:
                msg, col = "BLACK frame: close other camera apps or try another camera number", (0, 0, 255)
            else:
                msg, col = f"LCD not found: {e}", (0, 0, 255)
        cv2.rectangle(view, (0, 0), (w, 50), (0, 0, 0), -1)
        cv2.putText(view, msg, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2, cv2.LINE_AA)
        s = min(1.0, 1280 / w)
        cv2.imshow("camera setup (S settings, P photo, Q quit)", cv2.resize(view, None, fx=s, fy=s))

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("s") and WINDOWS:
            cap.set(cv2.CAP_PROP_SETTINGS, 1)
        if k == ord("a"):
            auto_on = not auto_on
            set_auto_exposure(cap, auto_on)
            print("auto exposure", "ON" if auto_on else "OFF (manual)")
        if k in (ord("["), ord("]")):
            auto_on = False
            print(f"exposure = {step_exposure(cap, k == ord(']')):g}")
        if k == ord("p"):
            out_dir.mkdir(exist_ok=True)
            f = out_dir / f"cam{index}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
            cv2.imwrite(str(f), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print("saved", f)
    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())

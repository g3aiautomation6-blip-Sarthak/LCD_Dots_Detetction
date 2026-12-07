"""Open the webcam driver's own settings dialog (exposure, gain, focus, contrast ...)
with a live preview, to set up a camera such as the Logitech C930e for the tester.

    python camera_settings.py            # camera 0
    python camera_settings.py 1          # another camera
    python camera_settings.py --list     # show which camera numbers give a picture

Keys in the preview window:
    S  open the driver settings dialog again
    P  save a photo into "reference images"
    Q  quit

The preview shows how much of the LCD is pure white.  Lower the exposure until the
dots are clearly visible and the white share is close to 0 %.
"""

import os
import sys
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from display_tester.locate import LcdNotFound, locate_lcd  # noqa: E402


def open_camera(index, width=1920, height=1080):
    """Open a camera through DirectShow (needed for the driver dialog) in MJPG mode
    (full frame rate at 1080p).  The size must be set BEFORE the MJPG format: in the
    other order the C930e delivers only black frames."""
    print(f"opening camera {index} ...", flush=True)
    done = threading.Event()

    def watchdog():                                    # a stuck camera driver blocks forever
        if not done.wait(20):
            print(f"\ncamera {index} is not responding (driver stuck or camera used by another program).\n"
                  "Close other camera programs, unplug the camera, plug it back in, and try again.", flush=True)
            os._exit(2)

    threading.Thread(target=watchdog, daemon=True).start()
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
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


def main():
    if "--list" in sys.argv:
        list_cameras()
        return 0
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    cap, first = open_camera(index)
    if cap is None:
        print(f"camera {index} could not be opened. Run:  python camera_settings.py --list")
        return 1
    if first is None or first.mean() <= 3:
        print(f"camera {index} gives black frames. Close the web tester / Windows Camera app "
              "(only one program can use the camera), or try another number:  python camera_settings.py --list")
    else:
        print(f"camera {index}: {first.shape[1]}x{first.shape[0]}")
    print("opening the camera settings dialog (it may appear behind other windows) ...", flush=True)
    cap.set(cv2.CAP_PROP_SETTINGS, 1)                  # opens the driver settings dialog
    out_dir = ROOT / "reference images"
    print("S = settings dialog   P = save photo   Q = quit")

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
        if k == ord("s"):
            cap.set(cv2.CAP_PROP_SETTINGS, 1)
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

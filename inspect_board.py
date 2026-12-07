#!/usr/bin/env python
"""Display board functional tester - command line.

Examples
  python inspect_board.py Images_dataset                 # every photo in a folder = one board
  python inspect_board.py photo1.jpg photo2.jpg -o out   # chosen photos
  python inspect_board.py --camera 0                     # live camera, SPACE inspects a frame
  python inspect_board.py img.jpg --screen CHAR_TEST     # force the expected screen

Exit code: 0 = board PASS, 1 = FAIL, 2 = RETAKE / INCOMPLETE, 3 = usage error.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

from display_tester.inspector import inspect_file, inspect_image
from display_tester.plan import TestPlan, sequence_verdict
from display_tester.report import annotate, write_report

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
EXIT = {"PASS": 0, "FAIL": 1}


def collect(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        elif p.is_file():
            files.append(p)
        else:
            print(f"warning: {p} not found", file=sys.stderr)
    return files


def print_result(res):
    leds = ", ".join(f"{l['key']}={l['state']}" for l in res.leds)
    print(f"{res.verdict:7s} {Path(res.source).name:28s} {res.screen_id:11s} "
          f"match {res.screen_match:4.0%}  LEDs: {leds}  ({res.seconds}s)")
    for ln in res.lines:
        print("          |" + ln.replace("█", "#") + "|")
    for m in res.reasons:
        print("          - " + m)


def save_annotated(res, img, out_dir):
    ann_dir = out_dir / "annotated"
    ann_dir.mkdir(parents=True, exist_ok=True)
    name = Path(res.source).stem + ".jpg"
    cv2.imwrite(str(ann_dir / name), annotate(res, img), [cv2.IMWRITE_JPEG_QUALITY, 88])
    res.annotated_path = f"annotated/{name}"


def finish(results, plan, out_dir, write):
    board, per_screen = sequence_verdict(plan, results)
    print("\nScreens: " + "  ".join(f"{k}={v}" for k, v in per_screen.items()))
    print(f"BOARD VERDICT: {board}")
    if write:
        page = write_report(results, out_dir, board, per_screen, plan)
        print(f"Report: {page.resolve()}")
    return EXIT.get(board, 2)


def run_files(args, plan):
    files = collect(args.inputs)
    if not files:
        print("no images found", file=sys.stderr)
        return 3
    out_dir = Path(args.out)
    results = []
    for f in files:
        img = cv2.imread(str(f))
        res = inspect_image(img, plan, source=str(f), screen_id=args.screen)
        print_result(res)
        if not args.no_report and img is not None:
            save_annotated(res, img, out_dir)
        results.append(res)
    return finish(results, plan, out_dir, not args.no_report)


def run_camera(args, plan):
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"cannot open camera {args.camera}", file=sys.stderr)
        return 3
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    out_dir = Path(args.out)
    (out_dir / "captures").mkdir(parents=True, exist_ok=True)
    results, last = [], None
    print("SPACE = inspect current frame   R = reset board   Q / ESC = finish")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("camera read failed", file=sys.stderr)
            break
        view = frame.copy()
        cv2.putText(view, "SPACE inspect  R reset  Q finish", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 255, 255), 2, cv2.LINE_AA)
        if last is not None:
            colour = {"PASS": (0, 200, 0), "FAIL": (0, 0, 255)}.get(last.verdict, (0, 165, 255))
            cv2.putText(view, f"{last.verdict} {last.screen_id}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX,
                        1.4, colour, 3, cv2.LINE_AA)
        scale = 1280 / view.shape[1]
        cv2.imshow("display tester", cv2.resize(view, None, fx=scale, fy=scale))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            results, last = [], None
            print("-- board reset --")
        if key == ord(" "):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = out_dir / "captures" / f"frame_{stamp}.jpg"
            cv2.imwrite(str(path), frame)
            last = inspect_image(frame, plan, source=str(path), screen_id=args.screen)
            print_result(last)
            save_annotated(last, frame, out_dir)
            results.append(last)
            ann = cv2.imread(str(out_dir / last.annotated_path))
            cv2.imshow("result", cv2.resize(ann, None, fx=0.6, fy=0.6))
    cap.release()
    cv2.destroyAllWindows()
    if not results:
        return 2
    return finish(results, plan, out_dir, True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Camera-based functional test of the display board.")
    ap.add_argument("inputs", nargs="*", help="image files or folders (all photos = one board)")
    ap.add_argument("-o", "--out", default="results", help="output folder for report (default: results)")
    ap.add_argument("-p", "--plan", default=None, help="test plan JSON (default: config/test_plan.json)")
    ap.add_argument("-s", "--screen", default=None, help="force the expected screen id instead of auto-detect")
    ap.add_argument("-c", "--camera", type=int, default=None, help="use live camera with this index")
    ap.add_argument("--no-report", action="store_true", help="console output only")
    args = ap.parse_args(argv)

    plan = TestPlan.load(args.plan)
    if args.screen and args.screen not in {s.id for s in plan.screens}:
        print(f"unknown screen {args.screen}; plan has: {', '.join(s.id for s in plan.screens)}", file=sys.stderr)
        return 3
    if args.camera is not None:
        return run_camera(args, plan)
    if not args.inputs:
        ap.print_help()
        return 3
    return run_files(args, plan)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())

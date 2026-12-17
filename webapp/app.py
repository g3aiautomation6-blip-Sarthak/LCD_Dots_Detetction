"""Web app for the display board tester.

One board = one set of 5 photos (spots with the display off, dots, alnum, keys, leds).  Each photo can be taken
live with the browser camera or uploaded from the device; it is inspected as soon as
it arrives and the board verdict updates when all steps are in.

Run:   python webapp/app.py                  -> http://localhost:5000
       python webapp/app.py --https          -> https://<pc-ip>:5000 (live camera on phones)
"""

import argparse
import json
import re
import socket
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_from_directory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from display_tester import paths  # noqa: E402
from display_tester.inspector import inspect_image  # noqa: E402
from display_tester.plan import TestPlan, sequence_verdict  # noqa: E402
from display_tester.report import annotate, write_report  # noqa: E402

RUNS = paths.RUNS
MAX_SIDE = 2400            # phone photos are downscaled to about the size the tool was tuned on
PLAN = TestPlan.load()

app = Flask(__name__, template_folder=str(paths.TEMPLATES))
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

_lock = threading.Lock()
_runs = {}                 # run_id -> {"meta": {...}, "results": {screen_id: InspectionResult}}


# ----------------------------------------------------------------------------- helpers

def _safe_id(s):
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", s or ""):
        abort(400, "bad run id")
    return s


def _decode(file_storage):
    data = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        abort(400, "not an image")
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def _run(run_id, create=True):
    with _lock:
        if run_id not in _runs:
            if not create:
                abort(404)
            _runs[run_id] = {"meta": {"id": run_id, "serial": "", "started": datetime.now().isoformat(timespec="seconds")},
                             "results": {}}
        return _runs[run_id]


def _result_json(run_id, res):
    d = res.to_dict()
    d["annotated_url"] = f"/runs/{run_id}/{res.annotated_path}?t={int(time.time() * 1000)}"
    d["photo_url"] = f"/runs/{run_id}/{res.photo_path}"
    return d


def _board(run_id):
    run = _run(run_id)
    results = list(run["results"].values())
    board, per_screen = sequence_verdict(PLAN, results)
    done = sum(v != "NOT_TESTED" for v in per_screen.values())
    if done < len(PLAN.screens) and board != "FAIL":
        board = "INCOMPLETE"
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=True)
    ordered = [run["results"][s.id] for s in PLAN.screens if s.id in run["results"]]
    write_report(ordered, out, board, per_screen, PLAN)
    summary = dict(run["meta"], board=board, screens=per_screen, done=done,
                   updated=datetime.now().isoformat(timespec="seconds"))
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return dict(board=board, screens=per_screen, done=done, total=len(PLAN.screens),
                report_url=f"/runs/{run_id}/index.html")


# ----------------------------------------------------------------------------- routes

@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/plan")
def api_plan():
    return jsonify(board=PLAN.board, screens=[
        dict(id=s.id, title=s.title, kind=s.kind, lines=[l.replace("#", "█") for l in s.lines], leds=s.leds)
        for s in PLAN.screens])


@app.post("/api/run")
def api_new_run():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]
    run = _run(run_id)
    run["meta"]["serial"] = (request.json or {}).get("serial", "")[:64] if request.is_json else ""
    (RUNS / run_id).mkdir(parents=True, exist_ok=True)
    return jsonify(run_id=run_id)


@app.post("/api/run/<run_id>/serial")
def api_serial(run_id):
    run = _run(_safe_id(run_id))
    run["meta"]["serial"] = (request.json or {}).get("serial", "")[:64]
    return jsonify(ok=True)


@app.post("/api/run/<run_id>/check")
def api_check(run_id):
    """Inspect one photo.  form: image=<file>, screen=<id>|auto"""
    run_id = _safe_id(run_id)
    run = _run(run_id)
    if "image" not in request.files:
        abort(400, "no image")
    screen = request.form.get("screen", "auto")
    if screen != "auto" and screen not in {s.id for s in PLAN.screens}:
        abort(400, "unknown screen")
    img = _decode(request.files["image"])

    out = RUNS / run_id
    (out / "photos").mkdir(parents=True, exist_ok=True)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%H%M%S_%f")[:-3]
    tag = screen if screen != "auto" else "auto"
    photo_name = f"{tag}_{stamp}.jpg"
    cv2.imwrite(str(out / "photos" / photo_name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    res = inspect_image(img, PLAN, source=photo_name, screen_id=None if screen == "auto" else screen)
    if screen == "auto" and res.screen_id not in {s.id for s in PLAN.screens}:
        res.screen_id = res.screen_id or "UNKNOWN"
    ann_name = f"{res.screen_id}_{stamp}.jpg"
    cv2.imwrite(str(out / "annotated" / ann_name), annotate(res, img), [cv2.IMWRITE_JPEG_QUALITY, 88])
    res.annotated_path = f"annotated/{ann_name}"
    res.photo_path = f"photos/{photo_name}"

    placed = res.screen_id in {s.id for s in PLAN.screens}
    if placed:
        with _lock:
            run["results"][res.screen_id] = res
    return jsonify(result=_result_json(run_id, res), placed=placed, board=_board(run_id))


@app.delete("/api/run/<run_id>/screen/<screen_id>")
def api_clear(run_id, screen_id):
    run = _run(_safe_id(run_id))
    with _lock:
        run["results"].pop(screen_id, None)
    return jsonify(board=_board(run_id))


@app.get("/api/run/<run_id>")
def api_get_run(run_id):
    """Results of a board already tested (reopen from history, or after a reload)."""
    run_id = _safe_id(run_id)
    f = RUNS / run_id / "results.json"
    if not f.exists():
        abort(404)
    data = json.loads(f.read_text(encoding="utf-8"))
    summ = RUNS / run_id / "summary.json"
    meta = json.loads(summ.read_text(encoding="utf-8")) if summ.exists() else {}
    items = []
    for d in data.get("images", []):
        d["annotated_url"] = f"/runs/{run_id}/{d.get('annotated', '')}"
        items.append(d)
    screens = data.get("screens") or {s.id: "NOT_TESTED" for s in PLAN.screens}
    done = sum(v != "NOT_TESTED" for v in screens.values())
    return jsonify(run_id=run_id, serial=meta.get("serial", ""), results=items,
                   board=dict(board=data.get("board_verdict") or "INCOMPLETE", screens=screens, done=done,
                              total=len(PLAN.screens), report_url=f"/runs/{run_id}/index.html"))


@app.get("/api/history")
def api_history():
    items = []
    for f in sorted(RUNS.glob("*/summary.json"), reverse=True)[:30]:
        try:
            items.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    return jsonify(items)


@app.get("/runs/<run_id>/<path:fname>")
def run_file(run_id, fname):
    return send_from_directory(RUNS / _safe_id(run_id), fname)


# ----------------------------------------------------------------------------- main

def _lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Display board tester web app")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = reachable from phones on the same Wi-Fi")
    ap.add_argument("--https", action="store_true",
                    help="self-signed HTTPS so phone browsers allow the live camera (needs: pip install cryptography)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page in a browser on start")
    a = ap.parse_args(argv)
    RUNS.mkdir(parents=True, exist_ok=True)
    ssl = None
    if a.https:
        try:
            import cryptography  # noqa: F401
            ssl = "adhoc"
        except ImportError:
            print("--https needs the 'cryptography' package:  pip install cryptography")
            return 1
    scheme = "https" if ssl else "http"
    print(f"\n  Display board tester running:\n    this PC : {scheme}://localhost:{a.port}\n"
          f"    phone   : {scheme}://{_lan_ip()}:{a.port}   (same Wi-Fi)\n"
          f"    files   : {paths.HOME}\n    close this window (or Ctrl+C) to stop\n")
    if not a.no_browser:
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"{scheme}://localhost:{a.port}")).start()
    app.run(host=a.host, port=a.port, threaded=True, ssl_context=ssl, debug=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())

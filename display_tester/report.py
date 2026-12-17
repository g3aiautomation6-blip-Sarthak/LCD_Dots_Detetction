"""Annotated result images and an HTML / JSON / CSV report."""

import csv
import html
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import font
from .grid import COLS, ROWS
from .plan import WILDCARD

COL = {
    "PASS": (60, 170, 60), "FAIL": (40, 40, 220), "RETAKE": (0, 150, 240),
    "ok": (60, 200, 60), "wrong_char": (40, 40, 230), "dot_defect": (40, 40, 230), "char_missing": (40, 40, 230),
    "unreadable": (0, 160, 255), "wild": (170, 170, 170),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX
MONO = cv2.FONT_HERSHEY_PLAIN


def _txt(s):
    return s.replace(font.FULL_BLOCK, "#")


def _put(img, text, org, scale=0.7, colour=(30, 30, 30), thick=1, face=FONT):
    cv2.putText(img, text, org, face, scale, colour, thick, cv2.LINE_AA)


def _put_mono(img, text, org, colour, step=34, scale=1.9, thick=2):
    """Draw text on a fixed character grid so the two LCD lines line up."""
    x, y = org
    for ch in text:
        (tw, _), _ = cv2.getTextSize(ch, MONO, scale, thick)
        cv2.putText(img, ch, (x + (step - tw) // 2, y), MONO, scale, colour, thick, cv2.LINE_AA)
        x += step


def annotate(res, img):
    """Return a single composite BGR image explaining the verdict."""
    W = 1600
    banner = np.full((90, W, 3), COL.get(res.verdict, (90, 90, 90)), np.uint8)
    title = f"{res.verdict}   {res.screen_title or 'no screen'}"
    _put(banner, title, (24, 60), 1.6, (255, 255, 255), 3)
    _put(banner, Path(res.source).name, (W - 520, 58), 0.9, (255, 255, 255), 2)

    win, lat, rd = res._window, res._lattice, res._reading
    if win is not None and lat is None:
        # screen-off spot check: no character grid, ring every spot found on the glass
        lcd = win.warped.copy()
        for s in res.spots:
            r = int(max(22, np.sqrt(s["area"]) * 1.6))
            cv2.circle(lcd, (int(s["x"]), int(s["y"])), r, (0, 0, 255), 4)
            _put(lcd, s["where"], (int(s["x"]) + r + 6, int(s["y"]) + 8), 0.8, (0, 0, 255), 2)
    elif win is not None:
        lcd = win.warped.copy()
        issues = {(i.row, i.col): i.kind for i in res.cell_issues}
        for r in range(ROWS):
            for c in range(COLS):
                q = lat.cell_quad(c, r).astype(np.int32)
                exp = res.expected_lines[r][c] if res.expected_lines else " "
                kind = issues.get((r, c), "wild" if exp == WILDCARD else "ok")
                cv2.polylines(lcd, [q], True, COL[kind], 2 if kind in ("ok", "wild") else 5)
        # dots that were read as lit
        C = lat.dot_centres()
        for cell in rd.cells:
            ys, xs = np.nonzero(cell.bits)
            for j, i in zip(ys, xs):
                x, y = C[cell.row, cell.col, j, i]
                cv2.circle(lcd, (int(x), int(y)), 2, (255, 255, 255), -1)
        # faulty dots: red X = not glowing, orange X = half glowing, magenta box = extra
        hx, hy = lat.dot_pitch[0] * 0.42, lat.dot_pitch[1] * 0.42
        for iss in res.cell_issues:
            for kind, colour in (("missing", (0, 0, 255)), ("weak", (0, 140, 255)), ("extra", (255, 0, 255)),
                                 ("dark", (0, 0, 255))):
                for j, i in iss.dots.get(kind, []):
                    x, y = C[iss.row, iss.col, j, i]
                    if kind in ("extra", "dark"):
                        cv2.rectangle(lcd, (int(x - hx), int(y - hy)), (int(x + hx), int(y + hy)), colour, 2)
                    else:
                        cv2.line(lcd, (int(x - hx), int(y - hy)), (int(x + hx), int(y + hy)), colour, 3)
                        cv2.line(lcd, (int(x - hx), int(y + hy)), (int(x + hx), int(y - hy)), colour, 3)
    else:
        lcd = np.full((340, W, 3), 60, np.uint8)
        _put(lcd, "LCD window not found", (500, 190), 1.4, (255, 255, 255), 2)

    # bottom: photo with overlays (left) and text panel (right)
    photo = img.copy()
    k = photo.shape[1] / 800.0            # the photo is shown 800 px wide: size marks to match
    lw = max(1, int(round(3 * k)))
    if win is not None:
        cv2.polylines(photo, [win.quad.astype(np.int32)], True, (0, 255, 255), lw)
    for led in res.leds:
        cx, cy = map(int, led["centre"])
        r = int(led["radius"] * 1.6)
        good = led["expected"] in ("ANY", led["state"])
        colour = (0, 255, 0) if good else (0, 0, 255)
        cv2.circle(photo, (cx, cy), r, colour, lw)
        label = "NOT SEEN" if led["state"] == "NOT_VISIBLE" else led["state"]
        _put(photo, label, (cx + r + int(5 * k), cy + int(8 * k)), 0.8 * k, colour, max(1, int(round(2 * k))))
    ph = cv2.resize(photo, (800, int(800 * photo.shape[0] / photo.shape[1])))
    ph = ph[:600] if ph.shape[0] >= 600 else cv2.copyMakeBorder(ph, 0, 600 - ph.shape[0], 0, 0,
                                                                 cv2.BORDER_CONSTANT, value=(40, 40, 40))
    panel = np.full((600, 800, 3), 250, np.uint8)
    y = 40
    if win is not None and lat is None:
        _put(panel, "Display OFF: glass checked for black spots", (20, y), 0.8, (0, 0, 0), 2)
        y += 40
        _put(panel, f"{len(res.spots)} spot(s) found", (20, y), 0.75,
             (0, 0, 200) if res.spots else (0, 120, 0), 2)
        y += 10
    else:
        _put(panel, "LCD reads:", (20, y), 0.8, (0, 0, 0), 2)
    for ln in res.lines:
        y += 36
        _put_mono(panel, "|" + _txt(ln) + "|", (30, y), (20, 20, 20))
    if res.expected_lines:
        y += 46
        _put(panel, f"Expected ({res.screen_id}, match {res.screen_match:.0%}):", (20, y), 0.8, (0, 0, 0), 2)
        for ln in res.expected_lines:
            y += 36
            _put_mono(panel, "|" + _txt(ln) + "|", (30, y), (90, 90, 90))
    y += 40
    if lat is None and win is not None:
        _put(panel, f"glass grey level {res.backlight:.0f}", (20, y), 0.65, (60, 60, 60), 1)
    else:
        _put(panel, f"backlight {res.backlight:.0f}   dot contrast {res.lit_contrast:.3f}", (20, y), 0.65,
             (60, 60, 60), 1)
    y += 34
    for led in res.leds:
        good = led["expected"] in ("ANY", led["state"])
        _put(panel, f"{led['name']}: {led['state']}  (expect {led['expected']})", (20, y), 0.65,
             (0, 120, 0) if good else (0, 0, 200), 2)
        y += 30
    y += 10
    for msg in res.reasons[:6]:
        _put(panel, "- " + _txt(msg)[:70], (20, y), 0.58, (0, 0, 160), 1)
        y += 26
    if len(res.reasons) > 6:
        _put(panel, f"... and {len(res.reasons) - 6} more (see report)", (20, y), 0.58, (0, 0, 160), 1)

    return np.vstack([banner, lcd, np.hstack([ph, panel])])


def _badge(v):
    c = {"PASS": "#2e8b3a", "FAIL": "#c62828", "RETAKE": "#ef8a00", "INCOMPLETE": "#ef8a00",
         "NOT_TESTED": "#888"}.get(v, "#555")
    return f'<span class="badge" style="background:{c}">{html.escape(v)}</span>'


def write_report(results, out_dir, board=None, per_screen=None, plan=None):
    """Write index.html, results.json and results.csv into out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = [r.to_dict() for r in results]
    for d, r in zip(data, results):
        d["annotated"] = getattr(r, "annotated_path", "")

    (out / "results.json").write_text(json.dumps(dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        board_verdict=board, screens=per_screen, images=data), indent=2, ensure_ascii=False), encoding="utf-8")

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "verdict", "screen", "match", "line1", "line2", "red_led", "green_led", "reasons"])
        for d in data:
            leds = {l["key"]: l["state"] for l in d["leds"]}
            w.writerow([Path(d["source"]).name, d["verdict"], d["screen_id"], d["screen_match"],
                        *(d["lines"] + ["", ""])[:2], leds.get("red", ""), leds.get("green", ""),
                        " | ".join(d["reasons"])])

    rows = []
    for d in data:
        reasons = "".join(f"<li>{html.escape(m)}</li>" for m in d["reasons"]) or "<li class='ok'>all checks passed</li>"
        lines = "<br>".join(html.escape(l).replace(" ", "&nbsp;") for l in d["lines"])
        exp = "<br>".join(html.escape(l).replace(" ", "&nbsp;") for l in d["expected_lines"])
        leds = "<br>".join(f"{html.escape(l['name'])}: <b>{l['state']}</b> <span class='muted'>(expect {l['expected']})</span>"
                           for l in d["leds"])
        img = f'<a href="{html.escape(d["annotated"])}"><img src="{html.escape(d["annotated"])}"></a>' if d["annotated"] else ""
        rows.append(f"""
<section class="card">
  <header>{_badge(d['verdict'])} <b>{html.escape(Path(d['source']).name)}</b>
  <span class="muted">· {html.escape(d['screen_id'] or '-')} · match {d['screen_match']:.0%} · {d['seconds']} s</span></header>
  <div class="grid">
    <div>{img}</div>
    <div>
      <div class="label">LCD reads</div><div class="lcd">{lines}</div>
      <div class="label">Expected</div><div class="lcd exp">{exp}</div>
      <div class="label">Indicator LEDs</div><div>{leds}</div>
      <div class="label">Findings</div><ul>{reasons}</ul>
    </div>
  </div>
</section>""")

    summary = ""
    if board:
        cells = "".join(f"<tr><td>{html.escape(s.title)} <span class='muted'>({s.id})</span></td><td>{_badge(per_screen[s.id])}</td></tr>"
                        for s in plan.screens)
        summary = f"""<section class="card"><header>Board verdict {_badge(board)}
<span class="muted">· {html.escape(plan.board)}</span></header><table>{cells}</table></section>"""

    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Display board test report</title>
<style>
body{{font:15px/1.45 system-ui,Segoe UI,sans-serif;margin:24px auto;max-width:1300px;color:#222;background:#f4f5f7;padding:0 16px}}
h1{{font-size:22px;margin:0 0 4px}} .muted{{color:#777;font-weight:normal}}
.card{{background:#fff;border-radius:10px;box-shadow:0 1px 3px #0002;padding:16px 18px;margin:16px 0}}
.card header{{font-size:16px;margin-bottom:10px}}
.badge{{color:#fff;border-radius:6px;padding:2px 9px;font-weight:600;font-size:13px;margin-right:6px}}
.grid{{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:18px}}
.grid img{{width:100%;border-radius:6px;border:1px solid #ddd}}
.lcd{{font:20px/1.25 Consolas,monospace;background:#cfe0ff;color:#2a3b66;padding:6px 10px;border-radius:5px;display:inline-block;letter-spacing:1px}}
.lcd.exp{{background:#eee;color:#555}} .label{{font-size:12px;text-transform:uppercase;color:#888;margin:12px 0 4px}}
ul{{margin:4px 0;padding-left:20px}} li.ok{{color:#2e8b3a}} table td{{padding:4px 14px 4px 0}}
@media(max-width:900px){{.grid{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>Display board functional test</h1>
<div class="muted">{html.escape(plan.board if plan else '')} · generated {datetime.now():%Y-%m-%d %H:%M} · {len(data)} image(s)</div>
{summary}
{''.join(rows)}
</body></html>"""
    (out / "index.html").write_text(page, encoding="utf-8")
    return out / "index.html"

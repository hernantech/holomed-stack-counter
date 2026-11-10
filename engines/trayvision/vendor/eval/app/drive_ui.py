#!/usr/bin/env python3
"""Drive the app UI in headless Chromium: load, wait for a count, click each island row, screenshot. Usage: drive_ui.py OUT_DIR [port]"""
import json, os, sys, time
from playwright.sync_api import sync_playwright
out = sys.argv[1]; port = sys.argv[2] if len(sys.argv) > 2 else "8780"; os.makedirs(out, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1600, "height": 1000}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
    for _ in range(3): pg.goto(f"http://127.0.0.1:{port}/")   # reloads must keep working (a 2026-10-30 bug served the page once)
    pg.wait_for_function("document.getElementById('total').textContent !== '–'", timeout=600000)
    if os.environ.get("WAIT_OTHER"): pg.wait_for_selector("#isl tr.oth", timeout=600000)
    if os.environ.get("SNAPSHOT"):   # press SPACE (keyboard path), time press -> final snapshot result, then also click the button once
        pg.focus("#recbtn")          # space must snapshot even with the Record button focused (and must NOT toggle recording)
        rec0 = pg.inner_text("#recbtn"); t0 = time.time(); pg.keyboard.press("Space")
        pg.wait_for_function("document.getElementById('status').textContent === 'snapshot'", timeout=30000)
        pg.wait_for_function("document.getElementById('lbl').textContent.includes('SNAPSHOT') && !document.getElementById('lbl').textContent.includes('provisional')", timeout=900000)
        snap_secs = round(time.time() - t0, 1); time.sleep(1.0)
        pg.screenshot(path=os.path.join(out, "ui_snapshot.png"))
        snap_info = dict(press_to_final_s=snap_secs, rec_button_unchanged=(pg.inner_text("#recbtn") == rec0), label=pg.inner_text("#lbl"), reads=pg.inner_text("#reads"))
        t1 = time.time(); pg.click("#snapbtn"); pg.wait_for_function("document.getElementById('status').textContent === 'snapshot'", timeout=30000)
        snap_info["button_starts_snapshot_s"] = round(time.time() - t1, 1)
    time.sleep(1.5); pg.screenshot(path=os.path.join(out, "ui_main.png"))
    rows = pg.query_selector_all("#isl tr"); info = dict(total=pg.inner_text("#total"), status=pg.inner_text("#status"), check=pg.inner_text("#check"), rows=[r.inner_text() for r in rows])
    for k in range(len(rows)):
        pg.query_selector_all("#isl tr")[k].click(); time.sleep(0.7)
        info.setdefault("details", []).append(pg.inner_text("#detail")); pg.screenshot(path=os.path.join(out, f"ui_island{k + 1}.png"))
    if os.environ.get("SNAPSHOT"): info["snapshot"] = snap_info
    info["errors"] = errs; json.dump(info, open(os.path.join(out, "ui_drive.json"), "w"), indent=1); print(json.dumps(info, indent=1)); b.close()

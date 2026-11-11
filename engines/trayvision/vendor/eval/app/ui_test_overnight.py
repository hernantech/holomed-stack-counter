#!/usr/bin/env python3
"""Browser test of the 2026-10-30 overnight additions: hand gate status, operator truth (show / mismatch flag / release), rule label,
snapshot. Usage: ui_test_overnight.py OUT_DIR PORT"""
import json, os, sys, time, urllib.request
from playwright.sync_api import sync_playwright
out, port = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); base = f"http://127.0.0.1:{port}"
def post(path, body=None):
    req = urllib.request.Request(base + path, data=json.dumps(body or {}).encode(), method="POST", headers={"Content-Type": "application/json"})
    try: return urllib.request.urlopen(req, timeout=10).read().decode()
    except urllib.error.HTTPError as e: return f"HTTP {e.code}: {e.read().decode()}"
R = {}
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1600, "height": 1000}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: m.type == "error" and errs.append(m.text))
    pg.goto(base + "/")
    pg.wait_for_function("document.getElementById('total').textContent !== '–'", timeout=900000); time.sleep(1)
    R["first_count"] = dict(total=pg.inner_text("#total"), label=pg.inner_text("#lbl"), src=pg.inner_text("#src"))
    R["operator_post"] = post("/api/operator_truth", dict(n=99, t=time.time(), text="truth is ninety nine (test)")); time.sleep(1.2)
    R["operator_shown"] = pg.inner_text("#oper"); pg.screenshot(path=os.path.join(out, "ui_operator.png"))
    pg.wait_for_function("document.getElementById('status').textContent === 'hand in tray'", timeout=900000); time.sleep(0.8)
    R["hand"] = dict(status=pg.inner_text("#status"), lanes=pg.inner_text("#kv")); pg.screenshot(path=os.path.join(out, "ui_hand.png"))
    R["operator_after_hand"] = pg.inner_text("#oper")
    pg.wait_for_function("document.getElementById('status').textContent !== 'hand in tray'", timeout=900000)
    t0 = time.time(); pg.keyboard.press("Space"); pg.wait_for_function("document.getElementById('lbl').textContent.includes('SNAPSHOT') && !document.getElementById('lbl').textContent.includes('provisional')", timeout=900000)
    R["snapshot_s"] = round(time.time() - t0, 1); time.sleep(1); pg.screenshot(path=os.path.join(out, "ui_snapshot.png"))
    R["snapshot"] = dict(total=pg.inner_text("#total"), label=pg.inner_text("#lbl"), reads=pg.inner_text("#reads"), rows=[r.inner_text() for r in pg.query_selector_all("#isl tr")])
    R["events"] = json.loads(urllib.request.urlopen(base + "/api/state").read().decode(), strict=False)["events"]
    R["errors"] = errs; b.close()
json.dump(R, open(os.path.join(out, "ui_test.json"), "w"), indent=1); print(json.dumps(R, indent=1))

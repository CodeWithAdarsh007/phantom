"""Browser QA for a processed session: play, click each face to solo it, check the video keeps running.

  python tests/browser/qa_composite.py <session_id> [out_dir]     (QA venv with playwright==1.49.1, Google Chrome)
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
BASE = "http://127.0.0.1:" + (ROOT / "runtime" / "phantom.port").read_text().strip()
SID = sys.argv[1]
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "artifacts" / "qa" / "composite")
OUT.mkdir(parents=True, exist_ok=True)
report = {"session": SID, "steps": [], "console": []}

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=["--autoplay-policy=no-user-gesture-required", "--disable-audio-output"])
    pg = b.new_page(viewport={"width": 1440, "height": 900})
    pg.on("console", lambda m: m.type in ("error", "warning") and report["console"].append(f"{m.type}: {m.text}"))
    pg.on("pageerror", lambda e: report["console"].append(f"pageerror: {e}"))
    pg.goto(f"{BASE}/#/lab?session={SID}")
    pg.wait_for_selector(".tp-play", timeout=30000)
    pg.wait_for_timeout(2500)
    pg.screenshot(path=str(OUT / "lab_loaded.png"))
    pg.click(".tp-play")
    pg.wait_for_timeout(1200)
    sess = json.loads(pg.evaluate(f"fetch('/api/sessions/{SID}').then(r => r.text())"))
    tracks = json.loads(pg.evaluate(f"fetch('/api/sessions/{SID}/json/tracks').then(r => r.text())"))
    fw, fh = tracks["frame_size"]
    box = pg.locator("canvas.ovl").bounding_box()
    vid_t = lambda: pg.evaluate("document.querySelector('video').currentTime")
    for sp in sess["speakers"]:
        tr = tracks["speakers"][str(sp["index"])]
        t_now = vid_t()
        slot = min(len(tr["boxes"]) - 1, int(t_now * tracks["fps"]))
        bx = tr["boxes"][slot] or next(x for x in tr["boxes"] if x)
        # the overlay canvas letterboxes the video (contain); map frame px → canvas px
        s = min(box["width"] / fw, box["height"] / fh)
        ox, oy = box["x"] + (box["width"] - fw * s) / 2, box["y"] + (box["height"] - fh * s) / 2
        cx, cy = ox + (bx[0] + bx[2]) / 2 * s, oy + (bx[1] + bx[3]) / 2 * s
        t0 = vid_t()
        pg.mouse.click(cx, cy)
        pg.wait_for_timeout(1500)
        solos = pg.eval_on_selector_all(".ch-s", "els => els.map(e => e.classList.contains('on'))")
        t1 = vid_t()
        report["steps"].append({"clicked": sp["name"], "solo_buttons_on": solos, "video_time_before": round(t0, 2),
                                "video_time_after": round(t1, 2), "still_playing": t1 > t0 + 1.0})
        pg.screenshot(path=str(OUT / f"solo_{sp['index']:02d}.png"))
    # fader on channel 2, mute on the last channel, while playing
    pg.click(".ch-s.on")  # un-solo
    faders = pg.locator(".ch-ctl input[type=range]")  # channel faders only (the first page slider is the seek bar)
    if faders.count() >= 2:
        faders.nth(1).fill("40")
    pg.locator(".ch-m").nth(len(sess["speakers"]) - 1).click()  # mute the last speaker channel
    pg.wait_for_timeout(800)
    report["after_mix_edit"] = {"mute_on": pg.eval_on_selector_all(".ch-m", "els => els.map(e => e.classList.contains('on-red'))"),
                                "fader_values": pg.eval_on_selector_all(".ch-ctl input[type=range]", "els => els.map(e => e.value)"),
                                "video_time": round(vid_t(), 2)}
    pg.screenshot(path=str(OUT / "mixed.png"))
    pg.goto(f"{BASE}/#/bench")
    pg.wait_for_timeout(3500)
    pg.screenshot(path=str(OUT / "bench_experiments.png"))
    b.close()
(OUT / "report.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

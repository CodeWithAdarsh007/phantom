"""Browser QA (needs Playwright + Google Chrome; run from a separate venv: pip install playwright==1.49.1).
Visual QA: screenshot every PHANTOM page in real Chrome and collect console errors."""
import json, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:" + (Path(__file__).resolve().parents[2] / "runtime" / "phantom.port").read_text().strip()
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "artifacts" / "qa" / "screenshots")
OUT.mkdir(parents=True, exist_ok=True)
SID = sys.argv[2] if len(sys.argv) > 2 else ""
PAGES = ["lab", "live", "signal", "models", "bench", "transcripts", "settings"]
errors = {}

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True,
                          args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required"])
    for vw, vh in [(1366, 768), (1440, 900)]:
        ctx = b.new_context(viewport={"width": vw, "height": vh}, device_scale_factor=1)
        if SID:
            ctx.add_init_script(f"localStorage.setItem('phantom.prefs.v1', JSON.stringify({{device:'auto',mode:'BALANCED',session:'{SID}'}}))")
        pg = ctx.new_page()
        pg.on("console", lambda m, k=None: m.type in ("error", "warning") and errors.setdefault(pg.url, []).append(f"{m.type}: {m.text}"))
        pg.on("pageerror", lambda e: errors.setdefault(pg.url, []).append(f"pageerror: {e}"))
        for name in PAGES:
            q = f"?session={SID}" if SID and name in ("lab", "signal", "transcripts") else ""
            pg.goto(f"{BASE}/#/{name}{q}")
            pg.wait_for_timeout(3500 if name in ("lab", "signal") else 1500)
            pg.screenshot(path=str(OUT / f"{name}_{vw}.png"), full_page=True)
        for lay in ["overlay", "mixer", "lips", "waves", "sizes", "score"]:
            pg.goto(f"{BASE}/#/production?layout={lay}{'&session=' + SID if SID else ''}")
            pg.wait_for_timeout(3000)
            pg.screenshot(path=str(OUT / f"prod_{lay}_{vw}.png"))
        ctx.close()
    b.close()
(OUT / "console.json").write_text(json.dumps(errors, indent=1))
print(json.dumps(errors, indent=1)[:4000])

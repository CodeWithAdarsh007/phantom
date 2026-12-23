"""Browser QA (needs Playwright + Google Chrome; run from a separate venv: pip install playwright==1.49.1).
End-to-end Live Studio test in real Chrome with a file-backed fake camera + microphone (synthetic S03)."""
import json, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

import subprocess
ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "artifacts" / "qa" / "fake_devices"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "artifacts" / "qa" / "live"); OUT.mkdir(parents=True, exist_ok=True)
PORT = (ROOT / "runtime" / "phantom.port").read_text().strip()
if not (D / "s03.y4m").exists():  # Chrome's file-backed fake camera/mic from the SYNTHETIC S03 clip
    D.mkdir(parents=True, exist_ok=True)
    src = ROOT / "data" / "benchmarks" / "S03_three_speakers"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src / "mixture.mp4"), "-vf", "scale=640:360,fps=25", "-pix_fmt", "yuv420p", str(D / "s03.y4m")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src / "mixture.wav"), "-ar", "48000", "-ac", "1", str(D / "s03.wav")], check=True)
MODE = sys.argv[2] if len(sys.argv) > 2 else "BALANCED"
RUN_S = float(sys.argv[3]) if len(sys.argv) > 3 else 40
log = []
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-video-capture={D/'s03.y4m'}", f"--use-file-for-fake-audio-capture={D/'s03.wav'}",
        "--autoplay-policy=no-user-gesture-required",
        # QA only: Chrome's fake audio output has its own clock. With the Mac idle, the real output device stopped
        # rendering and even a bare AudioContext froze (measured 2026-12-23), which stalls capture too.
        "--disable-audio-output"])
    ctx = b.new_context(viewport={"width": 1440, "height": 900})
    ctx.add_init_script(f"localStorage.setItem('phantom.prefs.v1', JSON.stringify({{device:'auto',mode:'{MODE}',session:null}}))")
    pg = ctx.new_page()
    pg.on("console", lambda m: log.append(f"{m.type}: {m.text}"))
    pg.on("pageerror", lambda e: log.append(f"pageerror: {e}"))
    pg.goto(f"http://127.0.0.1:{PORT}/#/live")
    pg.wait_for_timeout(1500)
    pg.click("text=START LIVE")
    pg.wait_for_timeout(6000)
    pg.screenshot(path=str(OUT / "01_started.png"))
    # click the three face tiles: S03 layout tiles 360x288 at x 40/460/880, y 216 in a 1280x720 canvas
    box = pg.locator(".live-stage canvas").bounding_box()
    vw, vh = 1280, 720
    s = min(box["width"] / vw, box["height"] / vh)
    ox = box["x"] + (box["width"] - vw * s) / 2; oy = box["y"] + (box["height"] - vh * s) / 2
    for i, tx in enumerate([40, 460, 880]):
        # click the middle of the face box area (tile centre, upper half)
        pg.mouse.click(ox + (tx + 180) * s, oy + (216 + 120) * s)
        pg.wait_for_timeout(400)
    t0 = time.time()
    shots = 0
    while time.time() - t0 < RUN_S:
        pg.wait_for_timeout(5000)
        shots += 1
        if shots in (2, 6):
            pg.screenshot(path=str(OUT / f"02_running_{shots}.png"))
    diag = pg.evaluate("window.__phantomLiveDiag")
    metrics = pg.locator(".metrics").inner_text()
    chans = pg.locator(".chans").inner_text()
    pg.screenshot(path=str(OUT / "03_final.png"))
    pg.click("text=STOP")
    pg.wait_for_timeout(1500)
    b.close()
res = {"diag": diag, "mode": MODE, "run_s": RUN_S, "metrics": metrics, "channels": chans, "console": log[-40:]}
(OUT / "result.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

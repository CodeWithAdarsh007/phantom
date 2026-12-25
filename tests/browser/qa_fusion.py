"""Browser QA for EP.006 Fusion Studio (Playwright + Google Chrome, separate venv: pip install playwright==1.49.1).

Real Chrome, file-backed fake camera + microphone from the SYNTHETIC S02 clip (two GRID speakers, CC BY 4.0).
Start PHANTOM with ECHO's headless harness as its ECHO, e.g.
    (cd ../project-echo && .venv/bin/python scripts/phantom_harness.py --port 8766 &)
    PHANTOM_ECHO_URL=http://127.0.0.1:8766 ./scripts/start.sh
    python tests/browser/qa_fusion.py artifacts/ep006/qa_fusion STABLE B 25

Measures the browser's own playback latency (capture clock -> scheduled output, per chunk) and checks the
selection, lifecycle and ECHO panels against live messages. GRID speech never says "Echo", so ECHO correctly
refuses to act on it; the suite checks that the utterances arrive and are refused for that reason.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "artifacts" / "qa" / "fake_devices"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "artifacts" / "ep006" / "qa_fusion"); OUT.mkdir(parents=True, exist_ok=True)
PRESET = sys.argv[2] if len(sys.argv) > 2 else "STABLE"
MODE = sys.argv[3] if len(sys.argv) > 3 else "B"
RUN_S = float(sys.argv[4]) if len(sys.argv) > 4 else 25
ASR = os.environ.get("QA_ASR", "")  # optional: whistle | whisper-small | whisper-turbo (default: the dashboard default)
PORT = (ROOT / "runtime" / "phantom.port").read_text().strip()
if not (D / "s02.y4m").exists():
    D.mkdir(parents=True, exist_ok=True)
    src = ROOT / "data" / "benchmarks" / "S02_two_speakers"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "2", "-i", str(src / "mixture.mp4"), "-vf", "scale=640:360,fps=25", "-pix_fmt", "yuv420p", str(D / "s02.y4m")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "2", "-i", str(src / "mixture.wav"), "-ar", "48000", "-ac", "1", str(D / "s02.wav")], check=True)

log, msgs = [], []
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=[
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-video-capture={D / 's02.y4m'}", f"--use-file-for-fake-audio-capture={D / 's02.wav'}",
        "--autoplay-policy=no-user-gesture-required", "--disable-audio-output"])
    ctx = b.new_context(viewport={"width": 1440, "height": 1000})
    ctx.add_init_script(f"localStorage.setItem('phantom.fusion.preset','{PRESET}');localStorage.setItem('phantom.fusion.mode','{MODE}');"
                        + (f"localStorage.setItem('phantom.fusion.asr','{ASR}');" if ASR else "localStorage.removeItem('phantom.fusion.asr');")
                        + "localStorage.setItem('phantom.prefs.v1', JSON.stringify({device:'auto',mode:'ECO',session:null}))")
    pg = ctx.new_page()
    pg.on("console", lambda m: log.append(f"{m.type}: {m.text}"))
    pg.on("pageerror", lambda e: log.append(f"pageerror: {e}"))
    pg.on("websocket", lambda ws: ws.on("framereceived", lambda f: msgs.append(f) if isinstance(f, str) else None))
    pg.goto(f"http://127.0.0.1:{PORT}/#/fusion")
    pg.wait_for_timeout(1500)
    pg.click(".p-stage .btn.primary.big")
    pg.wait_for_timeout(7000)
    box = pg.locator(".f-stage canvas").bounding_box()
    vw, vh = 640, 360  # fake camera size; S02 tiles 360x288 at x 140 / 780 on a 1280x720 canvas
    s = min(box["width"] / vw, box["height"] / vh)
    ox = box["x"] + (box["width"] - vw * s) / 2; oy = box["y"] + (box["height"] - vh * s) / 2
    k = vw / 1280
    pg.mouse.click(ox + (140 + 180) * k * s, oy + (216 + 120) * k * s)  # face of speaker 1
    pg.wait_for_timeout(int(RUN_S * 1000 * 0.6))
    pg.screenshot(path=str(OUT / "01_speaker1.png"))
    attn1 = pg.locator(".f-attn").inner_text()
    pg.keyboard.press("2")                                             # keyboard: second face from the left
    pg.wait_for_timeout(int(RUN_S * 1000 * 0.4))
    pg.screenshot(path=str(OUT / "02_speaker2.png"))
    attn2 = pg.locator(".f-attn").inner_text()
    diag = pg.evaluate("(() => { const d = window.__phantomFusionDiag; return {diag: d.diag, e2e: d.e2e.slice(), lead: d.lead, underruns: d.underruns, catchups: d.catchups}; })()")
    metrics = pg.locator(".f-metrics").inner_text()
    echo = pg.locator(".f-echo").inner_text()
    gest = pg.locator(".f-gest").inner_text()
    for v in ("split", "stage", "telemetry"):   # 9:16 recording views, live data
        pg.evaluate("v => { const s = document.querySelector('.p-stage select[aria-label=View]'); s.value = v; s.dispatchEvent(new Event('change')); }", v)
        pg.wait_for_timeout(1200)
        pg.screenshot(path=str(OUT / f"view_{v}.png"))
    pg.click(".f-exit")
    pg.wait_for_timeout(300)
    pg.click("text=END SESSION")
    pg.wait_for_timeout(5000)
    after_end = pg.locator(".f-attn").inner_text()
    b.close()

parsed = [json.loads(m) for m in msgs if m.startswith("{")]
types = {}
for m in parsed:
    types[m.get("type")] = types.get(m.get("type"), 0) + 1
e2e = sorted(diag["e2e"])
res = {"classification": "SYNTHETIC S02 (GRID) through Chrome fake devices", "preset": PRESET, "mode": MODE, "asr": ASR or "default", "run_s": RUN_S,
       "playback_latency_ms_median": round(e2e[len(e2e) // 2], 1) if e2e else None,
       "playback_latency_ms_p95": round(e2e[int(len(e2e) * 0.95) - 1], 1) if e2e else None,
       "lead_ms": round(diag["lead"] * 1000), "underruns": diag["underruns"], "catchups": diag.get("catchups"), "diag": diag["diag"],
       "attention_after_click": attn1, "attention_after_key_2": attn2, "attention_after_end": after_end,
       "lifecycle_seen": sorted({m["state"] for m in parsed if m.get("type") == "lifecycle"}),
       "echo_results": [{k: m.get(k) for k in ("routed", "reason", "transcript", "epoch", "track")} for m in parsed if m.get("type") == "echo_result"],
       "utterance_events": [{k: m.get(k) for k in ("status", "epoch", "track", "reason", "seconds")} for m in parsed if m.get("type") == "utterance"][:30],
       "message_types": types, "metrics": metrics, "echo_panel": echo, "gesture_panel": gest,
       "session_ended": [m for m in parsed if m.get("type") == "session_ended"], "console": log[-30:]}
(OUT / "result.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("preset", "mode", "asr", "playback_latency_ms_median", "playback_latency_ms_p95", "lead_ms", "underruns", "catchups",
                                      "lifecycle_seen", "message_types")}, indent=1))
print("echo results:", json.dumps(res["echo_results"][:6], indent=1))
print("errors:", [l for l in log if "error" in l.lower()][:10])

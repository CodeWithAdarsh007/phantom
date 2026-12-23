"""Production export for an evaluated controlled experiment.

Runs the normal session exporter (tracking, landmarks, mouth crops, waveforms, spectrograms, PHANTOM stems,
sync data) and adds an ``experiment/`` folder next to it: the composite, the mixture, the ground-truth
stems, PHANTOM's stems, labelled A/B/C comparison videos and the benchmark results. Everything lands in
production_assets/ (gitignored). Local source paths and voiceprints are never copied.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

from backend.config import PRODUCTION_DIR, SAMPLE_RATE
from backend.media import io as mio
from backend.storage import sessions as store

LABEL = "CONTROLLED COMPOSITE · separately recorded takes, layered · not a live multi-person recording"


def _text(img, text, org, scale, color, bg=(24, 24, 24)):
    import cv2
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
    x, y = org
    cv2.rectangle(img, (x - 10, y - th - 12), (x + tw + 10, y + base + 8), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, 2, cv2.LINE_AA)


def comparison_video(session_dir: Path, tracks: dict, speaker: dict, take: int, wavs: list[tuple[str, Path]],
                     out: Path, width: int = 1280, color=(56, 255, 215)) -> None:
    """The composite three times in a row, each pass with a different soundtrack and a burned-in label;
    the selected face is boxed. Same video timeline in every pass, so lips line up with each soundtrack."""
    import cv2
    src = session_dir / "input.mov"
    info = mio.probe(src)
    h = int(round(info.height * width / info.width / 2) * 2)
    fps = 30
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(src), "-vf", f"fps={fps},scale={width}:{h}",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True)
    frames = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, width, 3)
    tr = tracks["speakers"][str(speaker["index"])]
    sx = width / tracks["frame_size"][0]
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{h}",
                            "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                            str(out.with_suffix(".video.mp4"))], stdin=subprocess.PIPE)
    for label, _ in wavs:
        for k, f in enumerate(frames):
            img = f.copy()
            slot = min(len(tr["boxes"]) - 1, int(k / fps * tracks["fps"]))
            b = tr["boxes"][slot]
            if b and tr["visible"][slot]:
                x0, y0, x1, y1 = [int(v * sx) for v in b]
                cv2.rectangle(img, (x0, y0), (x1, y1), color[::-1], 4)
                _text(img, f"{speaker['name'].upper()} · take {take}", (x0, max(30, y0 - 14)), 0.7, (24, 24, 24), color[::-1])
            _text(img, label, (24, 48), 1.0, (56, 255, 215)[::-1] if "PHANTOM" in label else (255, 255, 255))
            _text(img, LABEL, (24, h - 24), 0.55, (230, 230, 230))
            enc.stdin.write(img.tobytes())
    enc.stdin.close()
    enc.wait()
    n = len(frames)
    seg = int(round(n / fps * SAMPLE_RATE))
    audio = []
    for _, w in wavs:
        x = mio.read_wav(w)[0][:seg]
        x = np.pad(x, (0, seg - len(x)))
        audio.append(x)
    mio.write_wav(out.with_suffix(".audio.wav"), np.concatenate(audio))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin", "-i", str(out.with_suffix(".video.mp4")), "-i", str(out.with_suffix(".audio.wav")),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)], check=True)
    out.with_suffix(".video.mp4").unlink()
    out.with_suffix(".audio.wav").unlink()


def export_experiment(exp_dir: Path, progress=None) -> Path:
    from backend.exports.production import export_production_assets
    say = progress or (lambda d: None)
    meta = json.loads((exp_dir / "experiment.json").read_text())
    res_p = exp_dir / "evaluation" / "results.json"
    if not res_p.exists():
        raise ValueError("evaluate the experiment first")
    res = json.loads(res_p.read_text())
    sid = meta["session"]
    say({"progress": 0.05, "stage": "session", "text": "session assets (tracking, landmarks, waveforms, spectrograms)"})
    export_production_assets(sid, include_embeddings=False, include_frames=False)
    root = PRODUCTION_DIR / sid / "experiment"
    if root.exists():
        shutil.rmtree(root)
    for sub in ("video", "audio/ground_truth", "audio/phantom_extracted", "audio/comparisons", "comparison_videos", "benchmark"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    say({"progress": 0.3, "stage": "copy", "text": "composite, mixture, stems"})
    shutil.copy2(exp_dir / "input" / "composite.mov", root / "video" / "composite_master_h264_pcm24.mov")
    if (exp_dir / "references" / "composite_share.mp4").exists():
        shutil.copy2(exp_dir / "references" / "composite_share.mp4", root / "video" / "composite_share_aac.mp4")
    shutil.copy2(exp_dir / "references" / "mixture_48k.wav", root / "audio" / "original_mixture_48k.wav")
    sess = store.load(sid)
    sd = store.session_dir(sid)
    take_of = {r["speaker"]: r["source"] for r in res["rows"] if r.get("source")}
    for s in meta["sources"]:
        i = s["source"]
        shutil.copy2(exp_dir / "references" / "stems_48k" / f"source_{i:02d}.wav", root / "audio" / "ground_truth" / f"take_{i:02d}_48k.wav")
        shutil.copy2(exp_dir / "references" / "stems_16k" / f"source_{i:02d}.wav", root / "audio" / "ground_truth" / f"take_{i:02d}_16k.wav")
    for sp in sess["speakers"]:
        shutil.copy2(sd / "audio" / f"speaker_{sp['index']:02d}.wav",
                     root / "audio" / "phantom_extracted" / f"{sp['name'].replace(' ', '_').lower()}_take_{take_of.get(sp['index'], 0):02d}.wav")
    ev_audio = exp_dir / "evaluation" / "audio"
    for f in sorted(ev_audio.glob("*.wav")):
        shutil.copy2(f, root / "audio" / "comparisons" / f.name)
    if (ev_audio / "baseline_tiger").exists():
        shutil.copytree(ev_audio / "baseline_tiger", root / "audio" / "comparisons" / "baseline_tiger", dirs_exist_ok=True)
    shutil.copy2(res_p, root / "benchmark" / "results.json")
    shutil.copy2(exp_dir / "references" / "layout.json", root / "benchmark" / "layout.json")
    pub = {k: v for k, v in meta.items() if k not in ("run",)}
    (root / "benchmark" / "experiment.json").write_text(json.dumps(pub, indent=1))
    tracks = json.loads((sd / "analysis" / "tracks.json").read_text())
    colors = {1: (215, 255, 56), 2: (118, 184, 255), 3: (195, 174, 255)}
    for k, sp in enumerate(sess["speakers"]):
        say({"progress": 0.4 + 0.5 * k / len(sess["speakers"]), "stage": "video", "text": f"comparison video {sp['name']}"})
        tag = f"speaker_{sp['index']:02d}"
        take = take_of.get(sp["index"], 0)
        comparison_video(sd, tracks, sp, take, [("1 / 3  ORIGINAL MIXTURE (all three)", ev_audio / f"{tag}_1_mixture.wav"),
                                                (f"2 / 3  PHANTOM EXTRACTION · {sp['name']}", ev_audio / f"{tag}_2_phantom.wav"),
                                                (f"3 / 3  GROUND TRUTH · take {take} recorded alone", ev_audio / f"{tag}_3_ground_truth.wav")],
                         root / "comparison_videos" / f"{sp['name'].replace(' ', '_').lower()}_mix_phantom_truth.mp4",
                         color=colors.get(sp["index"], (215, 255, 56)))
    (root / "README.txt").write_text(
        f"{LABEL}\n\nExperiment {meta['id']} · session {sid}\n"
        "video/            composite master (H.264 + 24-bit PCM, what PHANTOM was given) and an AAC share copy\n"
        "audio/            original mixture, ground-truth stems per take (48 and 16 kHz), PHANTOM stems, A/B/C comparisons, TIGER baseline\n"
        "comparison_videos/ per speaker: the composite with mixture → PHANTOM → ground truth soundtracks, selected face boxed\n"
        "benchmark/        results.json (all metrics), layout.json (composite geometry), experiment.json\n"
        "../               the standard PHANTOM session export: tracking, landmarks, mouth crops, waveforms, spectrograms, sync\n"
        "Personal recordings and biometric data: keep out of git and do not publish without consent.\n")
    say({"progress": 1.0, "stage": "done", "text": str(root)})
    return root


if __name__ == "__main__":
    import sys
    print(export_experiment(Path(sys.argv[1]), progress=lambda d: print(d.get("text"), flush=True)))

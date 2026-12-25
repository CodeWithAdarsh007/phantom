"""PHANTOM local API (FastAPI). Binds to 127.0.0.1; rejects cross-origin requests and WebSockets."""
from __future__ import annotations

import asyncio

import csv
import io
import json
import logging
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.config import ProcessingSettings, SAMPLE_RATE
from backend.jobs import JobManager
from backend.media import io as mio
from backend.storage import sessions as store

log = logging.getLogger("phantom.api")
MAX_UPLOAD_BYTES = 4 * 1024 ** 3
# Labels a user may set on a session. Benchmark sessions are labelled by the benchmark runner, not here.
SESSION_CLASSES = {"USER RECORDING", "CONTROLLED COMPOSITE"}
STARTED = time.time()


def uuid_hex() -> str:
    import uuid
    return uuid.uuid4().hex[:8]


def local_host(host: str | None) -> bool:
    """Host header must name this machine: blocks DNS-rebinding pages, which send their own host name."""
    if not host:
        return False
    name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    return name in ("127.0.0.1", "localhost", "[::1]")


def same_origin(origin: str | None, host: str | None) -> bool:
    if not origin:
        return True  # CLI tools, curl and same-origin GETs without Origin
    parsed = urlparse(origin)
    return parsed.hostname in ("127.0.0.1", "localhost") and parsed.netloc == host


def create_app(jobs: JobManager | None = None) -> FastAPI:
    config.ensure_dirs()
    jobs = jobs or JobManager()
    live_holder: dict = {}

    @asynccontextmanager
    async def lifespan(app):
        yield
        jobs.shutdown()
        eng = live_holder.get("engine")
        if eng:
            eng.stop()

    # FastAPI's built-in OpenTelemetry hooks are explicitly disabled: PHANTOM never exports traces or metrics.
    app = FastAPI(title="PHANTOM", version="0.5.0", lifespan=lifespan, docs_url="/api/docs", redoc_url=None,
                  telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False,
                             "auto_configure": False})
    app.state.jobs = jobs
    app.state.live_holder = live_holder  # the shared live engine / Fusion session (read by tests)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = request.headers.get("host")
        if not local_host(host) or not same_origin(request.headers.get("origin"), host):
            return JSONResponse({"detail": "Only same-origin local requests are allowed."}, status_code=403)
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Permissions-Policy"] = "camera=(self), microphone=(self)"
        return resp

    # ------------------------------------------------------------------ system
    @app.get("/api/health")
    def health(deep: bool = False):
        out = {"ok": True, "service": "phantom", "uptime_s": round(time.time() - STARTED, 1),
               "ffmpeg": bool(shutil.which("ffmpeg")), "models": {}}
        from backend.registry import load as reg_load
        reg = reg_load()
        for m in reg["models"]:
            out["models"][m["id"]] = {"installed": m["installed"], "required": m["required"]}
        out["ok"] = all(v["installed"] for v in out["models"].values() if v["required"]) and out["ffmpeg"]
        if deep:
            # A real inference: load Falcon (if needed) and run one 2 s window.
            try:
                from backend.separation.falcon import FalconExtractor
                fx = FalconExtractor.shared("auto")
                t = time.perf_counter()
                y = fx.window(np.zeros(32000, np.float32), np.full((50, 96, 96), 107, np.uint8))
                out["falcon_smoke"] = {"ok": bool(np.isfinite(y).all() and y.shape == (32000,)), "device": fx.device,
                                       "window_ms": round((time.perf_counter() - t) * 1000, 1)}
            except Exception as exc:  # noqa: BLE001
                out["ok"] = False
                out["falcon_smoke"] = {"ok": False, "error": str(exc)[:300]}
        return out

    @app.get("/api/status")
    def status():
        import psutil
        from backend.separation.falcon import FalconExtractor
        proc = psutil.Process()
        rss = proc.memory_info().rss
        for c in proc.children(recursive=True):
            try:
                rss += c.memory_info().rss
            except Exception:
                pass
        vm = psutil.virtual_memory()
        eng = live_holder.get("engine")
        import torch
        return {
            "rss_mb": round(rss / 1e6, 1), "system_memory_percent": vm.percent,
            "system_memory_available_mb": round(vm.available / 1e6),
            "cpu_percent": psutil.cpu_percent(interval=None),
            "mps_available": torch.backends.mps.is_available(), "cuda_available": torch.cuda.is_available(),
            "falcon_loaded": [f.device for f in FalconExtractor.loaded()],
            "jobs": jobs.active(), "live": eng.public_status() if eng else {"running": False},
            "port": config.PORT, "network_binding": config.HOST, "telemetry": "none",
        }

    @app.get("/api/registry")
    def registry():
        from backend.registry import with_runtime
        reg = with_runtime()
        reg["install_footprint"] = install_footprint()
        return reg

    @app.get("/api/devices")
    def devices():
        """Server-side audio devices (for routing info). Browser capture devices are listed by the browser."""
        try:
            import sounddevice as sd
            devs = [{"index": i, "name": d["name"], "inputs": d["max_input_channels"], "outputs": d["max_output_channels"]}
                    for i, d in enumerate(sd.query_devices())]
        except Exception as exc:  # noqa: BLE001
            return {"devices": [], "error": str(exc)}
        virtual = [d for d in devs if any(k in d["name"].lower() for k in ("blackhole", "loopback", "soundflower", "vb-cable"))]
        return {"devices": devs, "virtual_routing_devices": virtual,
                "blackhole_installed": any("blackhole" in d["name"].lower() for d in devs)}

    # ------------------------------------------------------------------ sessions
    @app.get("/api/sessions")
    def sessions():
        return {"sessions": store.list_sessions(), "jobs": jobs.active()}

    @app.post("/api/sessions")
    async def upload(file: UploadFile = File(...), name: str = Form(""), max_speakers: int = Form(3),
                     enhancement: bool = Form(False), av_offset_ms: float = Form(0.0), device: str = Form("auto"),
                     audio_channel: str = Form("mix")):
        suffix = Path(file.filename or "upload").suffix.lower()
        if suffix not in mio.ACCEPTED_SUFFIXES:
            raise HTTPException(415, f"Unsupported file type {suffix or '(none)'}; use MP4, MOV, MKV, WebM, WAV or M4A.")
        if not 1 <= max_speakers <= 6:
            raise HTTPException(422, "max_speakers must be between 1 and 6.")
        if device not in ("auto", "mps", "cpu", "cuda"):
            raise HTTPException(422, "device must be auto, mps, cpu or cuda.")
        config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(suffix=suffix, dir=config.UPLOADS_DIR)
        size = 0
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    os.unlink(tmp)
                    raise HTTPException(413, "File larger than 4 GB.")
                out.write(chunk)
        settings = ProcessingSettings(max_speakers=max_speakers, enhancement=enhancement, av_offset_ms=av_offset_ms,
                                      device=device)
        try:
            from backend.pipeline import create_session
            meta = create_session(Path(tmp), name or (file.filename or "recording"), settings, move=True,
                                  audio_channel=audio_channel)
        except mio.MediaError as exc:
            Path(tmp).unlink(missing_ok=True)
            raise HTTPException(422, str(exc))
        if meta.get("cache_hit"):
            return {"session": meta, "job": None, "cache_hit": True}
        job = _queue_processing(meta["id"])
        return {"session": meta, "job": job.public(), "cache_hit": False}

    def _queue_processing(sid: str):
        from backend.pipeline import process_session

        def run(sink, cancelled, sid=sid):
            return {"id": process_session(sid, sink, cancelled)["id"]}
        return jobs.submit("process", sid, run)

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str):
        try:
            meta = store.load(sid)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Session not found")
        meta.pop("traceback", None)
        meta["jobs"] = jobs.for_target(sid)
        return meta

    @app.patch("/api/sessions/{sid}")
    async def patch_session(sid: str, request: Request):
        body = await request.json()
        meta = _meta(sid)
        if "name" in body:
            meta["name"] = str(body["name"])[:120]
        if "classification" in body:
            if body["classification"] not in SESSION_CLASSES:
                raise HTTPException(422, f"classification must be one of {sorted(SESSION_CLASSES)}")
            meta["classification"] = body["classification"]
        for sp in body.get("speakers", []):
            for s in meta.get("speakers", []):
                if s["index"] == sp.get("index") and "name" in sp:
                    s["name"] = str(sp["name"])[:60] or s["name"]
        store.save(meta)
        return meta

    @app.delete("/api/sessions/{sid}")
    def delete_session(sid: str):
        _meta(sid)
        for j in jobs.for_target(sid):
            jobs.cancel(j["id"])
        store.delete(sid)
        return {"deleted": sid}

    @app.delete("/api/sessions/{sid}/derived/{what}")
    def delete_derived(sid: str, what: str):
        _meta(sid)
        if what not in ("embeddings", "transcripts", "crops", "all_derived"):
            raise HTTPException(422, "unknown data class")
        removed = store.delete_derived(sid, what)
        meta = store.load(sid)
        if what in ("embeddings", "all_derived"):
            meta.pop("identity", None)
        if what in ("transcripts", "all_derived"):
            meta.pop("transcripts", None)
        if what == "all_derived":
            meta["status"] = "deleted_derived"
        store.save(meta)
        return {"removed": removed}

    @app.post("/api/sessions/{sid}/process")
    async def reprocess(sid: str, request: Request):
        meta = _meta(sid)
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        s = ProcessingSettings(**{**meta["settings"], **{k: v for k, v in body.items() if k in ProcessingSettings.__dataclass_fields__}})
        meta["settings"] = s.cache_dict()
        from backend.pipeline import cache_key
        meta["cache_key"] = cache_key(meta["input_sha256"], s, meta.get("audio_channel", "mix"))
        meta["status"] = "queued"
        store.save(meta)
        return {"job": _queue_processing(sid).public()}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        if not jobs.cancel(job_id):
            raise HTTPException(404, "No running job with that id")
        return {"cancelled": job_id}

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        j = jobs.jobs.get(job_id)
        if not j:
            raise HTTPException(404, "unknown job")
        return j.public()

    def _meta(sid: str) -> dict:
        try:
            return store.load(sid)
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Session not found")

    @app.get("/api/sessions/{sid}/file/{rel:path}")
    def session_file(sid: str, rel: str):
        d = store.session_dir(sid).resolve()
        p = (d / rel).resolve()
        if d not in p.parents or not p.is_file():
            raise HTTPException(404, "not found")
        allowed = {".wav", ".mp4", ".jpg", ".png", ".json"}
        if p.suffix not in allowed or p.name == "session.json":
            raise HTTPException(403, "not served")
        return FileResponse(p)

    @app.get("/api/sessions/{sid}/spectrogram/{track}")
    def spectrogram(sid: str, track: str, enhanced: bool = False, max_frames: int = 1200):
        from backend.exports.signals import spectrogram_db
        p = _track_path(sid, track, enhanced)
        x, _ = mio.read_wav(p)
        spec, meta = spectrogram_db(x, max_frames=max_frames)
        return {"meta": meta, "db": spec.astype(np.int8).tolist()}

    def _track_path(sid: str, track: str, enhanced: bool = False) -> Path:
        d = store.session_dir(sid) / "audio"
        name = "original_mix.wav" if track == "original" else "residual.wav" if track == "residual" else f"speaker_{int(track):02d}.wav"
        p = (d / "enhanced" / name) if enhanced else (d / name)
        if not p.is_file():
            raise HTTPException(404, f"track {track} not available{' (enhanced)' if enhanced else ''}")
        return p

    @app.post("/api/sessions/{sid}/mix")
    async def mix(sid: str, request: Request):
        """Render the mixer state to WAV (and optionally MP4 with the original video)."""
        from backend.mixing.mixer import MixState, render
        body = await request.json()
        meta = _meta(sid)
        if meta.get("status") != "ready":
            raise HTTPException(409, "Session is not ready")
        state = MixState.from_dict(body)
        enhanced = bool(body.get("enhanced"))
        original, _ = mio.read_wav(_track_path(sid, "original", enhanced and _has_enh(sid)))
        tracks = {}
        for sp in meta["speakers"]:
            k = str(sp["index"])
            tracks[k] = mio.read_wav(_track_path(sid, k, enhanced))[0]
        y, report = render(tracks, original, state, body.get("automation"))
        d = store.session_dir(sid) / "exports"
        d.mkdir(exist_ok=True)
        stamp = time.strftime("%H%M%S")
        wav = d / f"mix_{stamp}.wav"
        mio.write_wav16(wav, y)
        (d / f"mix_{stamp}.json").write_text(json.dumps({"state": body, "report": report}, indent=1))
        out = {"wav": f"exports/{wav.name}", "report": report}
        if body.get("video"):
            mp4 = d / f"mix_{stamp}.mp4"
            src = store.session_dir(sid) / meta["input_file"]
            info = mio.probe(src)
            # Session audio starts at the input's first audio sample; restore the container offset.
            mio.mux_video_with_audio(src, wav, mp4, audio_delay=info.audio_start - info.video_start)
            out["mp4"] = f"exports/{mp4.name}"
        return out

    def _has_enh(sid: str) -> bool:
        return (store.session_dir(sid) / "audio" / "enhanced" / "original_mix.wav").is_file()

    @app.post("/api/sessions/{sid}/enhance")
    def enhance(sid: str, atten_lim_db: float = 100.0):
        meta = _meta(sid)
        if meta.get("status") != "ready":
            raise HTTPException(409, "Session is not ready")
        from backend.enhancement.service import enhance_session

        def run(sink, cancelled, sid=sid):
            sink({"stage": "enhance", "progress": 0.1, "text": "DeepFilterNet3"})
            info = enhance_session(store.session_dir(sid), [s["index"] for s in meta["speakers"]], atten_lim_db)
            m = store.load(sid)
            m["enhancement"] = info
            store.save(m)
            return info
        return {"job": jobs.submit("enhance", sid, run).public()}

    @app.post("/api/sessions/{sid}/transcribe")
    async def transcribe(sid: str, request: Request):
        body = await request.json()
        meta = _meta(sid)
        speakers = [int(s) for s in body.get("speakers", [s["index"] for s in meta.get("speakers", [])])]
        language = body.get("language")  # None = auto-detect
        model = body.get("model", "small")
        from backend.transcription.service import transcribe_session

        def run(sink, cancelled, sid=sid):
            return transcribe_session(sid, speakers, language=language, model=model, progress=sink, cancel=cancelled)
        return {"job": jobs.submit("transcribe", sid, run).public()}

    @app.get("/api/sessions/{sid}/json/{name}")
    def session_json(sid: str, name: str):
        d = store.session_dir(sid)
        files = {"tracks": d / "analysis" / "tracks.json", "sync": d / "analysis" / "sync.json",
                 "events": d / "analysis" / "events.json", "waveforms": d / "waveforms.json",
                 "identity": d / "embeddings" / "identity.json", "transcripts": d / "transcripts" / "transcripts.json"}
        p = files.get(name)
        if not p or not p.is_file():
            raise HTTPException(404, f"{name} not available")
        return Response(p.read_bytes(), media_type="application/json")

    @app.post("/api/sessions/{sid}/production")
    async def production(sid: str, request: Request):
        body = {}
        try:
            body = await request.json()
        except Exception:
            pass
        _meta(sid)
        from backend.exports.production import export_production_assets

        def run(sink, cancelled, sid=sid):
            return export_production_assets(sid, include_embeddings=bool(body.get("include_embeddings", False)),
                                            include_frames=bool(body.get("include_frames", True)), progress=sink)
        return {"job": jobs.submit("production", sid, run).public()}

    @app.post("/api/sessions/{sid}/crop_preview")
    def crop_preview(sid: str, speaker: int, every: int = 25):
        """Sprite of mouth crops actually fed to Falcon (one per `every` slots)."""
        import cv2
        p = store.session_dir(sid) / "analysis" / "crops" / f"speaker_{speaker:02d}.npy"
        if not p.is_file():
            raise HTTPException(404, "crops not available (deleted or not processed)")
        c = np.load(p, mmap_mode="r")
        idx = list(range(0, c.shape[0], max(1, every)))[:240]
        sprite = np.concatenate([c[i] for i in idx], axis=1) if idx else np.zeros((96, 96), np.uint8)
        ok, buf = cv2.imencode(".png", sprite)
        return Response(buf.tobytes(), media_type="image/png", headers={"X-Slots": ",".join(map(str, idx))})

    @app.get("/api/sessions/{sid}/crop/{speaker}/{slot}")
    def crop_at(sid: str, speaker: int, slot: int):
        import cv2
        p = store.session_dir(sid) / "analysis" / "crops" / f"speaker_{speaker:02d}.npy"
        if not p.is_file():
            raise HTTPException(404, "crops not available")
        c = np.load(p, mmap_mode="r")
        n = c.shape[0]
        slot = max(0, min(slot, n - 1))
        # always a 2 s window (8 crops) ending at `slot`, shifted right near the start of the clip
        start = max(0, min(slot - 49, n - 50))
        end = min(n - 1, start + 49)
        strip = np.concatenate([c[i] for i in range(start, end + 1, 7)], axis=1)
        ok, buf = cv2.imencode(".png", strip)
        return Response(buf.tobytes(), media_type="image/png")

    # ------------------------------------------------------------------ benchmarks
    @app.get("/api/benchmarks")
    def benchmarks():
        out = {}
        for p in sorted(config.BENCH_RESULTS_PATH.glob("*.json")):
            try:
                out[p.stem] = json.loads(p.read_text())
            except Exception:
                continue
        return out

    @app.get("/api/benchmarks/export.csv")
    def benchmarks_csv():
        p = config.BENCH_RESULTS_PATH / "scenarios.json"
        if not p.is_file():
            raise HTTPException(404, "no benchmark results yet")
        data = json.loads(p.read_text())
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["scenario", "title", "classification", "speaker", "source", "si_sdr_db", "si_sdr_mixture_db",
                    "si_sdri_db", "leakage_db", "artifact_db", "si_sdr_enhanced_db", "visible_fraction", "rtf"])
        for sc in data.values():
            for r in sc["rows"]:
                w.writerow([sc["scenario"], sc["title"], sc["classification"], r["speaker"], r.get("source"),
                            r.get("si_sdr"), r.get("si_sdr_mixture"), r.get("si_sdri"),
                            ";".join(map(str, r.get("leakage_db", []))), r.get("artifact_db"), r.get("si_sdr_enhanced"),
                            r.get("visible_fraction"), ";".join(map(str, sc.get("rtf_per_speaker", [])))])
        return PlainTextResponse(buf.getvalue(), media_type="text/csv",
                                 headers={"Content-Disposition": "attachment; filename=phantom_benchmarks.csv"})

    @app.get("/api/benchmarks/audio/{scenario}/{name:path}")
    def benchmark_audio(scenario: str, name: str):
        base = config.BENCH_DIR.resolve()
        p = (base / scenario / name).resolve()
        if base not in p.parents or p.suffix not in (".wav", ".mp4") or not p.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(p)

    @app.get("/api/benchmarks/artifact/{rel:path}")
    def benchmark_artifact(rel: str):
        base = (config.BENCH_RESULTS_PATH / "audio").resolve()
        p = (base / rel).resolve()
        if base not in p.parents or p.suffix not in (".wav",) or not p.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(p)

    # ------------------------------------------------------------------ controlled experiments
    # Generator, evaluation and export live in backend.experiments; inference never imports them.
    # Processing an experiment goes through exactly the same create_session + queue path as an upload,
    # with only the experiment's input clip.
    def _exp_dir(eid: str) -> Path:
        base = (config.DATA_DIR / "experiments").resolve()
        d = (base / eid).resolve()
        if base not in d.parents or not (d / "experiment.json").is_file():
            raise HTTPException(404, "unknown experiment")
        return d

    def _exp_public(d: Path) -> dict:
        m = json.loads((d / "experiment.json").read_text())
        r = d / "evaluation" / "results.json"
        m["results"] = json.loads(r.read_text()) if r.is_file() else None
        m["jobs"] = jobs.for_target("exp:" + m["id"])
        return m

    @app.get("/api/experiments")
    def experiments():
        base = config.DATA_DIR / "experiments"
        out = []
        for d in sorted(base.glob("*/experiment.json"), reverse=True) if base.is_dir() else []:
            try:
                out.append(_exp_public(d.parent))
            except Exception:
                continue
        return {"experiments": out}

    @app.get("/api/experiments/{eid}")
    def experiment(eid: str):
        return _exp_public(_exp_dir(eid))

    @app.get("/api/experiments/{eid}/audio/{name:path}")
    def experiment_audio(eid: str, name: str):
        base = (_exp_dir(eid) / "evaluation" / "audio").resolve()
        p = (base / name).resolve()
        if base not in p.parents or p.suffix != ".wav" or not p.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(p)

    @app.post("/api/experiments")
    async def create_experiment(files: list[UploadFile] = File(...), name: str = Form("controlled composite"),
                                levels: str = Form("natural"), gains_db: str = Form(""), noise: str = Form("none"),
                                snr_db: float = Form(10.0)):
        from backend.experiments.composite import CompositeConfig, make_experiment
        if not 2 <= len(files) <= 6:
            raise HTTPException(422, "upload 2 to 6 recordings of the same static camera view")
        if levels not in ("natural", "equal") or noise not in ("none", "pink"):
            raise HTTPException(422, "levels: natural|equal · noise: none|pink")
        try:
            gains = [float(x) for x in gains_db.split(",") if x.strip()]
        except ValueError:
            raise HTTPException(422, "gains_db: comma-separated numbers")
        tmpdir = Path(tempfile.mkdtemp(prefix="exp-", dir=config.UPLOADS_DIR))
        paths = []
        for i, f in enumerate(files):
            suffix = Path(f.filename or "take").suffix.lower()
            if suffix not in mio.ACCEPTED_SUFFIXES or suffix in (".wav", ".m4a"):
                shutil.rmtree(tmpdir, ignore_errors=True)
                raise HTTPException(415, f"{f.filename}: needs a video file (MP4, MOV, MKV, WebM)")
            p = tmpdir / f"take_{i + 1:02d}_{Path(f.filename or 'take').name}"
            with open(p, "wb") as out:
                while chunk := await f.read(1 << 20):
                    out.write(chunk)
            paths.append(p)
        cfg = CompositeConfig(levels=levels, gains_db=gains, noise=None if noise == "none" else noise, noise_snr_db=snr_db)

        def run(sink, cancelled, paths=paths, name=name, cfg=cfg, tmpdir=tmpdir):
            sink({"progress": 0.05, "stage": "composite", "text": "registering takes, segmenting, rendering"})
            try:
                d = make_experiment(paths, name, cfg, log=lambda m: sink({"text": str(m)[:200]}))
                # uploaded takes are kept with the experiment's references (never with its input)
                keep = d / "references" / "takes"
                keep.mkdir(exist_ok=True)
                for p in paths:
                    shutil.move(str(p), keep / p.name)
                (d / "references" / "sources_local.json").write_text(json.dumps([str(keep / p.name) for p in paths], indent=1))
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
            return {"id": d.name}
        return {"job": jobs.submit("experiment", "exp:new:" + uuid_hex(), run).public()}

    @app.post("/api/experiments/{eid}/process")
    def process_experiment(eid: str):
        from backend.pipeline import create_session
        d = _exp_dir(eid)
        m = json.loads((d / "experiment.json").read_text())
        clip = d / m["output"]["input_file"]
        fd, tmp = tempfile.mkstemp(suffix=clip.suffix, dir=config.UPLOADS_DIR)
        os.close(fd)
        shutil.copy2(clip, tmp)
        meta = create_session(Path(tmp), f"CONTROLLED COMPOSITE · {m['name']}", ProcessingSettings(), move=True)
        m["session"] = meta["id"]
        m["status"] = "processing"
        (d / "experiment.json").write_text(json.dumps(m, indent=1))
        if meta.get("cache_hit"):
            return {"session": meta, "job": None, "cache_hit": True}
        return {"session": meta, "job": _queue_processing(meta["id"]).public(), "cache_hit": False}

    @app.post("/api/experiments/{eid}/evaluate")
    def evaluate_experiment(eid: str):
        d = _exp_dir(eid)

        def run(sink, cancelled, d=d):
            from backend.experiments.evaluate import evaluate
            sink({"progress": 0.1, "stage": "evaluate", "text": "metrics, identity, TIGER baseline, sync"})
            r = evaluate(d, log=lambda m: sink({"text": str(m)[:200]}))
            return {"mean_si_sdri": r["mean_si_sdri"]}
        return {"job": jobs.submit("evaluate", "exp:" + eid, run).public()}

    @app.post("/api/experiments/{eid}/production")
    def experiment_production(eid: str):
        d = _exp_dir(eid)

        def run(sink, cancelled, d=d):
            from backend.experiments.production import export_experiment
            return {"path": str(export_experiment(d, progress=sink).relative_to(config.ROOT))}
        return {"job": jobs.submit("exp_production", "exp:" + eid, run).public()}

    # ------------------------------------------------------------------ commands
    @app.post("/api/command")
    async def command(request: Request):
        from backend.commands import parse_command
        body = await request.json()
        return parse_command(str(body.get("text", "")), int(body.get("n_speakers", 3)))

    # ------------------------------------------------------------------ live
    @app.websocket("/ws/live")
    async def live_ws(ws: WebSocket):
        if not local_host(ws.headers.get("host")) or not same_origin(ws.headers.get("origin"), ws.headers.get("host")):
            await ws.close(code=1008)
            return
        from backend.streaming.live import LiveEngine, serve_live
        fusion_lock = live_holder.get("fusion_lock")
        if fusion_lock is not None and fusion_lock.locked():
            # Fusion Studio owns the shared engine: a second client would restart it under Fusion and, on
            # disconnect, stop it (Fusion already refuses to start while Live Studio is running)
            await ws.close(code=1013, reason="Fusion Studio is using the live engine")
            return
        eng = live_holder.get("engine")
        if eng is None:
            eng = LiveEngine()
            live_holder["engine"] = eng
        await serve_live(ws, eng)

    @app.websocket("/ws/fusion")
    async def fusion_ws(ws: WebSocket):
        """EP.006 Fusion Studio: the live engine plus attention control, ECHO routing and gestures."""
        if not local_host(ws.headers.get("host")) or not same_origin(ws.headers.get("origin"), ws.headers.get("host")):
            await ws.close(code=1008)
            return
        from backend.fusion.session import FusionSession
        from backend.streaming.live import LiveEngine, serve_live
        eng = live_holder.get("engine")
        if eng is None:
            eng = LiveEngine()
            live_holder["engine"] = eng
        lock = live_holder.setdefault("fusion_lock", asyncio.Lock())
        # one Fusion client at a time, and never while a previous connection is still shutting the engine down
        # (its cleanup would otherwise stop the engine the new client has just started)
        if eng.running or lock.locked():
            await ws.close(code=1013, reason="the live engine is in use or still stopping")
            return
        async with lock:
            fusion = live_holder.get("fusion")
            if fusion is None or fusion.eng is not eng:
                fusion = FusionSession(eng)
                live_holder["fusion"] = fusion
            await serve_live(ws, eng, ext=fusion)

    # ------------------------------------------------------------------ frontend
    if config.FRONTEND_DIST.is_dir():
        app.mount("/assets", StaticFiles(directory=config.FRONTEND_DIST / "assets", check_dir=False), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            if path == "api" or path.startswith(("api/", "ws/")):
                raise HTTPException(404, "Unknown API route")
            p = (config.FRONTEND_DIST / path).resolve()
            if path and config.FRONTEND_DIST.resolve() in p.parents and p.is_file():
                return FileResponse(p)
            return FileResponse(config.FRONTEND_DIST / "index.html")
    return app


_FOOTPRINT: dict = {}


def install_footprint(max_age_s: float = 600.0) -> dict:
    """Disk usage of the install. Walking .venv takes seconds, so the result is cached for 10 minutes."""
    import time as _t
    if _FOOTPRINT and _t.time() - _FOOTPRINT["measured_at"] < max_age_s:
        return _FOOTPRINT["value"]
    value = _install_footprint()
    _FOOTPRINT.update(value=value, measured_at=_t.time())
    return value


def _install_footprint() -> dict:
    def du(p: Path) -> int:
        total = 0
        if p.is_file():
            return p.stat().st_size
        for f in p.rglob("*"):
            try:
                if f.is_file() and not f.is_symlink():
                    total += f.stat().st_size
            except OSError:
                pass
        return total
    root = config.ROOT
    return {"models_dir_bytes": du(root / "models"), "venv_bytes": du(root / ".venv") if (root / ".venv").exists() else None,
            "frontend_dist_bytes": du(config.FRONTEND_DIST) if config.FRONTEND_DIST.exists() else None,
            "data_dir_bytes": du(config.DATA_DIR) if config.DATA_DIR.exists() else None}

"""FusionSession: PHANTOM live engine + attention + ASR/ECHO routing + gestures, behind /ws/fusion.

Data flow (all local):
  browser mic+camera ─► LiveEngine (Falcon, selected face only) ─► extracted chunks (epoch-tagged)
      ├─► browser playback + waveforms (the engine's own binary messages, unchanged)
      └─► UtteranceSegmenter ─► final utterance ─► ECHO /api/phantom/utterance (session + epoch gated)
                                └► interim      ─► ECHO /api/phantom/transcribe (text only, never acts)
  camera frames ─► HandWorker (optional) ─► GestureSelector ─► AttentionController.select(…, "gesture")
  mouse / keys  ─────────────────────────────────────────────► AttentionController.select(…, "mouse")

Threads never wait on each other: every hand-off is a bounded queue or a latest-value mailbox, and a slow or
absent ECHO only ever costs routing (shown as DEGRADED), never PHANTOM's audio.

ASR modes ("asr")
  off       PHANTOM LIVE only (mode A)
  route     extracted utterances go to ECHO, which may act (modes B, C)
  compare   extracted utterance and the raw microphone over the same span are both transcribed, nothing is
            routed (mode D). The raw transcript is of the whole mixture (all voices) and is labelled so.

ASR backend ("asr_backend"): which of ECHO's installed speech recognisers transcribes PHANTOM's utterances
(whistle, whisper-turbo, ...). ECHO's own push-to-talk path is unaffected. Diagnostics ("diagnostics", off by
default): see backend/fusion/diagnostics.py.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque

import numpy as np

from backend.config import MODELS_DIR, SAMPLE_RATE
from backend.fusion.attention import AttentionController
from backend.fusion.diagnostics import DiagRecorder
from backend.fusion.echo_client import EchoClient, EchoUnavailable
from backend.fusion.enroll import Enrollment
from backend.fusion.gestures import HandWorker
from backend.fusion.segmenter import UtteranceSegmenter

log = logging.getLogger("phantom.fusion")
HAND_MODEL = MODELS_DIR / "mediapipe" / "hand_landmarker.task"
ASR_MODES = ("off", "route", "compare")
# Measured (EP.006 ASR study, project-echo/scripts/asr_bench.py + Chrome QA, docs/EP006_ASR_RELIABILITY.md):
# faster-whisper small (CPU int8, ECHO's existing fallback model) recognised commands with simulated residual
# leakage nearly as well as Whisper large-v3-turbo (58/60 vs 60/60 at -12 dB; Whistle 42/60) and, running on the
# CPU, did not disturb Falcon's playback. Turbo (MLX) shares the Apple GPU with Falcon and raised playback p95 from
# ~0.9 s to ~1.55 s with 6-7 underruns, so it is opt-in (best for Hindi). ECHO uses Whistle if a backend is missing.
DEFAULT_ASR_BACKEND = "whisper-small"
LIFECYCLE = ("IDLE", "LISTENING", "EXTRACTING", "TRANSCRIBING", "THINKING", "RESPONDING", "ACTION_EXECUTING",
             "TARGET_UNCERTAIN", "DEGRADED")
NOT_HANDLED = object()


class Mailbox:
    """Holds only the newest value."""

    def __init__(self):
        self._v = None
        self._cv = threading.Condition()

    def put(self, v):
        with self._cv:
            self._v = v
            self._cv.notify()

    def get(self, timeout: float):
        with self._cv:
            if self._v is None:
                self._cv.wait(timeout)
            v, self._v = self._v, None
            return v


class FusionSession:
    NOT_HANDLED = NOT_HANDLED

    def __init__(self, eng, echo: EchoClient | None = None):
        self.eng = eng
        self.echo = echo or EchoClient()
        self.settings = {"asr": "route", "gestures": False, "half_duplex": True, "interim": True,
                         "hinglish_fallback": False, "discord_alerts": False, "asr_backend": DEFAULT_ASR_BACKEND,
                         "compare_both_asr": True, "diagnostics": False}
        self.diag = DiagRecorder()
        self.asr_info: dict | None = None
        self.attention = AttentionController(eng.select, on_change=self._attention_changed)
        self.enrollment = Enrollment()
        self.segmenter = UtteranceSegmenter(self._seg_event)
        self.hands: HandWorker | None = None
        self._chunks: queue.Queue = queue.Queue(maxsize=64)
        self._finals: queue.Queue = queue.Queue(maxsize=4)
        self._interim = Mailbox()
        self._att_box = Mailbox()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._speaking_log: deque = deque(maxlen=200)   # (audio sample index, ECHO speaking) from state polls
        self.echo_state: dict | None = None
        self.echo_synced: tuple | None = None           # (session, epoch, state) ECHO last confirmed
        self.in_flight: dict | None = None              # final utterance waiting for ECHO
        self.lifecycle = ("IDLE", "")
        self.history: deque = deque(maxlen=30)
        self.stats = {"utterances": 0, "routed": 0, "gated": 0, "dropped_local": 0, "discarded": 0,
                      "chunk_queue_drops": 0, "final_queue_drops": 0, "interim": 0, "interim_busy": 0,
                      "speech_end_to_result_ms": deque(maxlen=50), "echo_ms": deque(maxlen=50), "asr_ms": deque(maxlen=50),
                      "speech_end_to_transcript_ms": deque(maxlen=50)}
        self.voice_last: dict | None = None
        self.running = False

    # ------------------------------------------------------------------ lifecycle
    def on_started(self):
        if self._threads:
            # "start" again without "stop" (the engine restarts itself): stop the previous workers first, or two
            # segmenter loops would split the chunk queue between them and cut every utterance into gaps
            self.on_stopping()
        self.eng.on_chunk = self._on_chunk
        self.eng.on_frame = self._on_frame
        self.attention._reset()  # the engine restarted its epoch counter: start a new session
        self.segmenter.reset()
        self._stop.clear()
        self.running = True
        for fn, name in ((self._seg_loop, "seg"), (self._final_loop, "echo-final"), (self._interim_loop, "echo-interim"),
                         (self._att_loop, "echo-attention"), (self._poll_loop, "echo-poll"),
                         (self._lifecycle_loop, "lifecycle"), (self._voice_loop, "voice")):
            th = threading.Thread(target=fn, name=f"fusion-{name}", daemon=True)
            th.start()
            self._threads.append(th)
        if self.settings["gestures"]:
            self._start_hands()
        if self.settings["asr"] != "off":
            threading.Thread(target=self._select_asr, daemon=True).start()
        if self.settings["diagnostics"]:
            self.diag.start(self.attention.session)
        self._att_box.put(self.attention.public())
        self._emit({"type": "fusion_state", **self.public()})

    def on_stopping(self):
        self.running = False
        self._stop.set()
        self._stop_hands()
        for th in self._threads:
            th.join(timeout=2)
        self._threads = []
        self.eng.on_chunk = None
        self.eng.on_frame = None
        self.segmenter.reset()

    def end_session(self) -> dict:
        """Stops capture processing, clears the selection, enrolled references and transcripts, and tells
        ECHO the session is over. The browser stops the camera and microphone when it receives this."""
        old = self.attention.session
        saved = self.diag.stop()
        self.settings["diagnostics"] = False
        self.on_stopping()
        self.eng.stop()
        self.attention.end_session()
        self.enrollment.clear()
        self.history.clear()
        self.voice_last = None
        for q in (self._chunks, self._finals):
            while not q.empty():
                q.get_nowait()
        try:
            self.echo.end(old)
            echo_ok = True
        except EchoUnavailable:
            echo_ok = False
        return {"type": "session_ended", "previous_session": old, "echo_notified": echo_ok,
                "cleared": ["selection", "enrolled voice references", "transcript history", "audio buffers"],
                "diagnostics_saved_to": str(saved) if saved else None}

    # ------------------------------------------------------------------ client messages
    def handle(self, data: dict):
        try:
            return self._handle(data)
        except (TypeError, ValueError, KeyError) as exc:
            # a malformed message gets an error reply; it must not end the session (serve_live stops the engine
            # when handle() raises)
            return {"type": "error", "message": f"bad {data.get('type')!r} message: {exc}"[:300]}

    def _handle(self, data: dict):
        typ = data.get("type")
        if typ == "select":
            targets = data.get("targets")
            track = data.get("track", targets[0] if targets else None)
            try:
                pub = self.attention.select(None if track is None else int(track), data.get("method", "mouse"))
            except ValueError as exc:
                return {"type": "error", "message": str(exc)}
            return {"type": "selected", "targets": self.eng.targets, "epoch": pub["epoch"]}
        if typ == "fusion":
            for k in ("gestures", "half_duplex", "interim", "hinglish_fallback", "discord_alerts", "compare_both_asr"):
                if k in data:
                    self.settings[k] = bool(data[k])
            if isinstance(data.get("asr_backend"), str) and data["asr_backend"] != self.settings["asr_backend"]:
                self.settings["asr_backend"] = data["asr_backend"][:40]
                self.diag.note(asr_backend=self.settings["asr_backend"])
                threading.Thread(target=self._select_asr, daemon=True).start()
            if "diagnostics" in data:
                self.settings["diagnostics"] = bool(data["diagnostics"])
                if self.settings["diagnostics"]:
                    self.diag.start(self.attention.session)
                else:
                    self.diag.stop()
            if data.get("asr") in ASR_MODES:
                self.settings["asr"] = data["asr"]
            if "require_voice_match" in data:
                self.attention.require_voice_match = bool(data["require_voice_match"])
            if self.running:
                (self._start_hands if self.settings["gestures"] else self._stop_hands)()
            return {"type": "fusion_state", **self.public()}
        if typ == "enroll":
            track = data.get("track", self.attention.track)
            if track is None:
                return {"type": "error", "message": "select the person who is enrolling first"}
            secs = float(min(8.0, max(3.0, data.get("seconds", 4.0))))
            threading.Thread(target=self._enroll, args=(int(track), secs), daemon=True).start()
            return {"type": "enrollment", "state": "recording", "track": int(track), "seconds": secs}
        if typ == "clear_enrollment":
            self.enrollment.clear(data.get("track"))
            self.voice_last = None
            self.attention.voice_check(None)
            return {"type": "enrollment", "state": "cleared", **self.enrollment.public()}
        if typ == "end_session":
            return self.end_session()
        if typ == "fusion_status":
            return {"type": "fusion_state", **self.public()}
        if typ == "diag_replay":
            threading.Thread(target=self._diag_replay, args=(data.get("uid"),), daemon=True).start()
            return {"type": "diag_replay", "state": "running", "uid": data.get("uid")}
        return NOT_HANDLED

    # ------------------------------------------------------------------ engine hooks (engine threads: be quick)
    def _on_chunk(self, track, epoch, start, chunk):
        if self.settings["asr"] == "off":
            return
        try:
            self._chunks.put_nowait((track, epoch, start, chunk))
        except queue.Full:
            self.stats["chunk_queue_drops"] += 1

    def _on_frame(self, t_ms, frame, faces):
        self.attention.observe(faces)
        if self.hands is not None:
            self.hands.current = self.attention.track
            self.hands.push(t_ms, frame, faces)

    def _attention_changed(self, pub: dict):
        self._att_box.put(pub)
        self._emit({"type": "attention", **pub})

    # ------------------------------------------------------------------ segmentation
    def _muted(self, start: int, end: int) -> bool:
        if not self.settings["half_duplex"]:
            return False
        # Each poll says whether ECHO was speaking when the microphone had delivered sample idx. A state holds
        # until the next poll; 300 ms of margin on both sides covers poll spacing and the room's echo.
        tail = int(0.3 * SAMPLE_RATE)
        log_ = list(self._speaking_log)
        if any(sp and start - tail <= idx <= end + tail for idx, sp in log_):
            return True
        before = [sp for idx, sp in log_ if idx <= start - tail]
        return bool(before and before[-1])

    def _seg_loop(self):
        while not self._stop.is_set():
            try:
                track, epoch, start, chunk = self._chunks.get(timeout=0.2)
            except queue.Empty:
                continue
            if track != self.attention.track:
                continue  # extracted audio of a face that is no longer selected
            try:
                self.segmenter.feed(track, epoch, start, chunk, self._muted(start, start + len(chunk)))
            except Exception:  # noqa: BLE001
                log.exception("segmenter failed")
                self.segmenter.reset()

    def _seg_event(self, ev: dict):
        typ = ev["type"]
        pub = {k: v for k, v in ev.items() if k not in ("pcm", "type")}
        if typ == "start":
            self._emit({"type": "utterance", "status": "capturing", **pub})
        elif typ == "discard":
            self.stats["discarded"] += 1
            if self.diag.active:
                self.diag.discard(ev)
            self._emit({"type": "utterance", "status": "discarded", **pub})
        elif typ == "interim":
            if self.settings["interim"]:
                self._interim.put(ev)
        elif typ == "final":
            self.stats["utterances"] += 1
            ev["t_final"] = time.time()
            ev["session"] = self.attention.session
            # speech end in wall time: the newest received sample is "now"
            ev["speech_end_wall"] = ev["t_final"] - max(0, self.eng.ring.end - ev["last_voiced_sample"]) / SAMPLE_RATE
            if self.diag.active:
                try:
                    self.diag.final(ev, self.eng.ring.read(ev["start_sample"], ev["end_sample"]), self.settings)
                except Exception:  # noqa: BLE001  diagnostics must never stop routing
                    log.exception("diagnostic save failed")
            self._emit({"type": "utterance", "status": "final", "seconds": round(len(ev["pcm"]) / SAMPLE_RATE, 2),
                        **{k: v for k, v in pub.items() if k not in ("session",)}})
            try:
                self._finals.put_nowait(ev)
            except queue.Full:
                self.stats["final_queue_drops"] += 1
                self._emit({"type": "utterance", "status": "dropped", "uid": ev["uid"],
                            "reason": "ECHO is still busy with earlier utterances"})

    # ------------------------------------------------------------------ ECHO workers
    def _final_loop(self):
        while not self._stop.is_set():
            try:
                ev = self._finals.get(timeout=0.2)
            except queue.Empty:
                continue
            mode = self.settings["asr"]
            if mode == "compare":
                self._compare(ev)
                continue
            if mode != "route":
                continue
            reason = self.attention.routable(ev["session"], ev["epoch"])
            if reason:
                self.stats["dropped_local"] += 1
                out = {"type": "echo_result", "uid": ev["uid"], "routed": False, "reason": reason, "sent": False}
                self.diag.result(ev["uid"], out)
                self._emit(out)
                continue
            deadline = time.time() + 1.0  # ECHO must know about this epoch before it hears the utterance
            while time.time() < deadline and (self.echo_synced or (None, None))[:2] != (ev["session"], ev["epoch"]):
                time.sleep(0.02)
            self.in_flight = {"uid": ev["uid"], "t": time.time()}
            t0 = time.time()
            try:
                r = self.echo.utterance(ev["session"], ev["epoch"], ev["track"], ev["pcm"], ev["uid"],
                                        allow_discord=self.settings["discord_alerts"], asr=self.settings["asr_backend"])
            except EchoUnavailable as exc:
                self.in_flight = None
                out = {"type": "echo_result", "uid": ev["uid"], "routed": False, "sent": True, "reason": f"ECHO unreachable: {exc}"[:300]}
                self.diag.result(ev["uid"], out)
                self._emit(out)
                continue
            t1 = time.time()
            self.in_flight = None
            echo_ms = round((t1 - t0) * 1000)
            e2e = round((t1 - ev["speech_end_wall"]) * 1000)
            self.stats["echo_ms"].append(echo_ms)
            if r.get("routed"):
                self.stats["routed"] += 1
                self.stats["speech_end_to_result_ms"].append(e2e)
            else:
                self.stats["gated"] += 1
            out = {"type": "echo_result", "uid": ev["uid"], "epoch": ev["epoch"], "track": ev["track"], "sent": True,
                   "routed": bool(r.get("routed")), "reason": r.get("reason") or r.get("gate_reason"),
                   "ignored": bool(r.get("ignored")), "transcript": r.get("transcript"), "stt_model": r.get("stt_model"),
                   "tool": r.get("tool"), "ok": r.get("ok"), "reply": r.get("reply"),
                   "result": _trim(r.get("result")),
                   "trace": [{"step": s.get("step"), "status": s.get("status"), "at_ms": s.get("at_ms"),
                              **{k: s[k] for k in ("model", "text", "ms", "tool", "router", "reason", "error") if k in s}}
                             for s in (r.get("trace") or [])][:14],
                   "latency": {"extraction_and_end_of_speech_ms": round((ev["t_final"] - ev["speech_end_wall"]) * 1000),
                               "echo_ms": echo_ms, "speech_end_to_result_ms": e2e,
                               **_trace_latency(r.get("trace") or [], (t0 - ev["speech_end_wall"]) * 1000)}}
            lat = out["latency"]
            if lat.get("asr_ms") is not None:
                self.stats["asr_ms"].append(lat["asr_ms"])
            if lat.get("speech_end_to_transcript_ms") is not None:
                self.stats["speech_end_to_transcript_ms"].append(lat["speech_end_to_transcript_ms"])
            self.history.appendleft({k: out[k] for k in ("uid", "epoch", "track", "routed", "reason", "transcript", "tool", "ok", "reply",
                                                         "stt_model")})
            self.diag.result(ev["uid"], out)
            self._emit(out)

    def _transcribe_retry(self, x: np.ndarray, backend: str | None, fallback: bool = False) -> dict:
        r: dict = {}
        for _ in range(40):  # transcribe-only answers busy instead of queueing; retry briefly
            try:
                r = self.echo.transcribe(x, fallback=fallback, asr=backend)
            except EchoUnavailable as exc:
                r = {"error": str(exc)[:200]}
            if not r.get("busy"):
                break
            time.sleep(0.1)
        return {k: r.get(k) for k in ("text", "ms", "label", "model", "language", "fallback", "error", "busy") if r.get(k) is not None}

    def _backends_to_compare(self) -> list[str]:
        sel = self.settings["asr_backend"]
        return [sel] + (["whistle"] if self.settings["compare_both_asr"] and sel != "whistle" else [])

    def _compare(self, ev: dict):
        raw = self.eng.ring.read(ev["start_sample"], ev["end_sample"])
        out = {"type": "asr_compare", "uid": ev["uid"], "epoch": ev["epoch"], "track": ev["track"], "rows": []}
        for be in self._backends_to_compare():
            for name, x in (("extracted", ev["pcm"]), ("raw_mixture", raw)):
                if x is None:
                    row = {"error": "audio no longer in the 20 s buffer"}
                else:
                    row = self._transcribe_retry(x, be, self.settings["hinglish_fallback"] and be == "whistle")
                out["rows"].append({"audio": name, "backend": be, **row})
                if be == self.settings["asr_backend"]:
                    out[name] = row
        out["note"] = "raw_mixture is the unprocessed microphone (every voice in the room), transcribed only for comparison; neither is routed"
        self.diag.result(ev["uid"], {"compare": out["rows"]})
        self._emit(out)

    def _diag_replay(self, uid: str | None):
        """Saved diagnostic utterance -> every installed backend, on the ASR input and on the raw microphone."""
        got = self.diag.load(uid)
        if got is None:
            self._emit({"type": "diag_replay", "state": "failed", "reason": "no saved diagnostic utterance (switch DIAGNOSTICS on first)"})
            return
        meta, x, raw = got
        names = [b["name"] for b in (self.echo_state or {}).get("asr_backends") or []] or ["whistle"]
        rows = []
        for be in names:
            for name, sig in (("asr_input", x), ("raw_mic", raw)):
                if sig is not None:
                    rows.append({"audio": name, "backend": be, **self._transcribe_retry(sig, be)})
        echo = meta.get("echo") or {}
        self._emit({"type": "diag_replay", "state": "done", "uid": meta["uid"], "epoch": meta.get("epoch"), "track": meta.get("track"),
                    "original": {"transcript": echo.get("transcript"), "stt_model": echo.get("stt_model"), "tool": echo.get("tool"),
                                 "reason": echo.get("reason")}, "rows": rows,
                    "note": "replayed from the saved files; nothing is routed"})

    def _select_asr(self):
        try:
            self.asr_info = self.echo.select_asr(self.settings["asr_backend"])
        except EchoUnavailable as exc:
            self.asr_info = {"error": f"ECHO unreachable: {exc}"[:200]}
        self._emit({"type": "asr_backend", "requested": self.settings["asr_backend"], **(self.asr_info or {})})

    def _interim_loop(self):
        while not self._stop.is_set():
            ev = self._interim.get(0.25)
            if ev is None or self.settings["asr"] == "off":
                continue
            if ev["uid"] != self.segmenter.uid:
                continue  # the utterance already ended; its final result is on the way
            try:
                r = self.echo.transcribe(ev["pcm"])
            except EchoUnavailable:
                continue
            if r.get("busy"):
                self.stats["interim_busy"] += 1
                continue
            self.stats["interim"] += 1
            self._emit({"type": "interim", "uid": ev["uid"], "epoch": ev["epoch"], "track": ev["track"],
                        "text": r.get("text", ""), "ms": r.get("ms"), "model": r.get("label")})

    def _att_loop(self):
        pending = None
        while not self._stop.is_set():
            pub = self._att_box.get(0.5)
            if pub is not None:
                pending = pub
            if pending is None:
                continue
            try:
                self.echo.attention(pending["session"], pending["epoch"], pending["track"], pending["method"], pending["state"])
                self.echo_synced = (pending["session"], pending["epoch"], pending["state"])
                pending = None
            except EchoUnavailable:
                self._stop.wait(1.0)  # keep the newest value and retry

    def _poll_loop(self):
        while not self._stop.is_set():
            try:
                st = self.echo.state()
                st["reachable"] = True
                self._speaking_log.append((self.eng.ring.end, bool(st.get("speaking"))))
                att = st.get("attention") or {}
                mine = self.attention.public()
                if (att.get("session"), att.get("epoch")) != (mine["session"], mine["epoch"]) and self.settings["asr"] == "route":
                    self.echo_synced = None
                    self._att_box.put(mine)  # ECHO restarted or lost us: re-announce the selection
            except EchoUnavailable as exc:
                st = {"reachable": False, "error": str(exc)[:200]}
            prev = self.echo_state
            self.echo_state = st
            if prev is None or _echo_view(prev) != _echo_view(st):
                self._emit({"type": "echo_state", **_echo_view(st)})
            self._stop.wait(0.2)

    # ------------------------------------------------------------------ lifecycle state
    def compute_lifecycle(self) -> tuple[str, str]:
        eng, att = self.eng, self.attention.public()
        if not eng.running:
            return "IDLE", "not running"
        echo = self.echo_state or {}
        routing = self.settings["asr"] == "route"
        if att["state"] == "TARGET_UNCERTAIN":
            return "TARGET_UNCERTAIN", att["reason"]
        phase = echo.get("phase") if echo.get("reachable") else None
        if routing and phase in ("ACTION_EXECUTING", "THINKING", "TRANSCRIBING") and self.in_flight:
            return phase, "ECHO is handling the selected speaker's utterance"
        if self.in_flight:
            return "TRANSCRIBING", "utterance sent to ECHO"
        if routing and phase == "RESPONDING":
            return "RESPONDING", "ECHO is speaking; PHANTOM is not listening (half-duplex)" if self.settings["half_duplex"] else "ECHO is speaking"
        degraded = []
        if routing and self.echo_state is not None and not echo.get("reachable", False):
            degraded.append("ECHO not reachable at " + self.echo.base)
        if eng.stats.get("degraded"):
            degraded.append("engine overloaded: lower-priority speakers dropped")
        if eng.stats.get("hop_fallback"):
            degraded.append("fell back to the 500 ms hop")
        if degraded:
            return "DEGRADED", "; ".join(degraded)
        if self.segmenter.in_speech:
            return "EXTRACTING", "selected speaker is talking"
        if att["track"] is not None:
            return "LISTENING", f"listening to face {att['track']}"
        return "IDLE", "nobody selected"

    def _lifecycle_loop(self):
        while not self._stop.is_set():
            lc = self.compute_lifecycle()
            if lc != self.lifecycle:
                self.lifecycle = lc
                self._emit({"type": "lifecycle", "state": lc[0], "reason": lc[1], "t": time.time()})
            self._stop.wait(0.1)

    # ------------------------------------------------------------------ voice consistency (enrolled references)
    def _enroll(self, track: int, secs: float):
        try:
            from backend.identity.embedder import SpeakerEmbedder
            emb = SpeakerEmbedder.shared()
            s0 = self.eng.ring.end
            need = s0 + int(secs * SAMPLE_RATE)
            deadline = time.time() + secs + 4
            while self.eng.ring.end < need and time.time() < deadline and self.eng.running:
                time.sleep(0.05)
            raw = self.eng.ring.read(s0, need)
            if raw is None:
                raise ValueError("microphone audio did not arrive")
            info = self.enrollment.add(track, raw, emb)
            self._emit({"type": "enrollment", "state": "done", **info, **self.enrollment.public()})
        except Exception as exc:  # noqa: BLE001
            self._emit({"type": "enrollment", "state": "failed", "track": track, "reason": str(exc)[:300]})

    def _voice_loop(self):
        emb = None
        while not self._stop.wait(1.5):
            t = self.attention.track
            if t is None or not self.enrollment.refs:
                continue
            dq = self.eng.recent_out.get(t)
            if not dq:
                continue
            x = np.concatenate(list(dq))[-3 * SAMPLE_RATE:]
            if 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9) < -45:
                continue  # silent: nothing to compare
            try:
                if emb is None:
                    from backend.identity.embedder import SpeakerEmbedder
                    emb = SpeakerEmbedder.shared()
                v = self.enrollment.compare(emb.embed(x), t)
            except Exception as exc:  # noqa: BLE001
                log.warning("voice comparison failed: %s", exc)
                continue
            self.voice_last = v
            self.attention.voice_check(v["conflict"])
            self._emit({"type": "voice", **v})

    # ------------------------------------------------------------------ gestures
    def _start_hands(self):
        if self.hands is not None:
            return
        if not HAND_MODEL.is_file():
            self.settings["gestures"] = False
            self._emit({"type": "gesture", "state": "UNAVAILABLE", "hands": [],
                        "reason": f"hand model missing ({HAND_MODEL.name}); run scripts/fetch_models.py --all"})
            return
        self.hands = HandWorker(HAND_MODEL, self._gesture_state)
        self.hands.start()

    def _stop_hands(self):
        if self.hands is not None:
            self.hands.stop()
            self.hands = None

    def _gesture_state(self, st: dict):
        if st.get("fire") is not None:
            try:
                self.attention.select(st["fire"], "gesture")
            except ValueError as exc:
                st["state"], st["reason"] = "REJECTED", str(exc)
        self._emit(st)

    # ------------------------------------------------------------------ output
    def _emit(self, obj: dict):
        self.eng._emit_json(obj)

    def public(self) -> dict:
        s = self.stats

        def med(d):
            return round(float(np.median(d))) if d else None
        hand_ms = self.hands.ms if self.hands else []
        return {"settings": dict(self.settings), "diagnostics": self.diag.public(), "asr_info": self.asr_info,
                "attention": self.attention.public(), "lifecycle": list(self.lifecycle),
                "enrollment": self.enrollment.public(), "echo": _echo_view(self.echo_state or {}), "echo_url": self.echo.base,
                "history": list(self.history)[:12],
                "stats": {k: v for k, v in s.items() if not isinstance(v, deque)} | {
                    "speech_end_to_result_ms_median": med(s["speech_end_to_result_ms"]),
                    "echo_ms_median": med(s["echo_ms"]), "asr_ms_median": med(s["asr_ms"]),
                    "speech_end_to_transcript_ms_median": med(s["speech_end_to_transcript_ms"]),
                    "hand_ms_median": round(float(np.median(hand_ms)), 1) if hand_ms else None}}


def _echo_view(st: dict) -> dict:
    keys = ("reachable", "error", "phase", "speaking", "pending_confirmation", "objects", "watch_rules", "attention", "asr_backends")
    v = {k: st.get(k) for k in keys if k in st}
    if isinstance(v.get("attention"), dict):
        a = v["attention"]
        v["attention"] = {k: a.get(k) for k in ("session", "epoch", "track", "target_state", "stats")}
    return v


def _trace_latency(trace: list, sent_after_speech_end_ms: float) -> dict:
    """Per-stage times from ECHO's own trace (at_ms counts from ECHO receiving the utterance)."""
    tx = [s for s in trace if s.get("step") == "TRANSCRIPT" and s.get("status") != "failed"]
    sel = next((s for s in trace if s.get("step") == "TOOL SELECTION"), None)
    out = {"asr_ms": round(sum(s.get("ms") or 0 for s in tx)) if tx else None}
    if tx and tx[-1].get("at_ms") is not None:
        out["speech_end_to_transcript_ms"] = round(sent_after_speech_end_ms + tx[-1]["at_ms"])
        if sel and sel.get("at_ms") is not None:
            out["echo_reasoning_ms"] = round(sel["at_ms"] - tx[-1]["at_ms"])
    return out


def _trim(x, depth=0):
    if depth > 3:
        return "…"
    if isinstance(x, dict):
        return {k: _trim(v, depth + 1) for k, v in list(x.items())[:20] if k not in ("proposal", "image", "jpeg", "frame")}
    if isinstance(x, list):
        return [_trim(v, depth + 1) for v in x[:20]]
    if isinstance(x, str):
        return x[:400]
    return x

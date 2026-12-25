// EP.006 Fusion Studio: PHANTOM (whose voice) × ECHO (what to do) × KINETIC-style gestures (who to listen to).
// Everything drawn here is live data from this session: camera frames, the microphone, PHANTOM's extracted
// audio, the server's tracks/attention/lifecycle messages and ECHO's actual results. Nothing is simulated;
// panels without data say so.
import { h, clear, toast, fmt } from '../services/dom';
import { fitCanvas } from '../components/canvas';
import { api } from '../services/api';
import { prefs } from '../services/state';
import type { Page } from './videolab';

interface Face { id: number; status: string; box: number[] | null; mouth: number[] | null; lips: number[][] | null; yaw: number | null }
type Dict = Record<string, any>;

const PRESETS: Record<string, { hop: number; guard: number; context: number; tip: string }> = {
  FAST: { hop: 250, guard: 80, context: 2, tip: '250 ms hop: about 250 ms less delay. Measured (synthetic GRID): ≤0.6 dB lower on distinct voices, 1–4 dB lower on similar voices.' },
  STABLE: { hop: 500, guard: 80, context: 2, tip: '500 ms hop, 2 s context: the EP.005 live setting.' },
  QUALITY: { hop: 500, guard: 80, context: 4, tip: '500 ms hop, 4 s context: more model context per window, more compute; latency rises by the extra compute.' },
};
const MODES: Record<string, { label: string; asr: string; gestures: boolean; tip: string }> = {
  A: { label: 'A · LIVE', asr: 'off', gestures: false, tip: 'PHANTOM LIVE: extraction and playback only, no speech recognition' },
  B: { label: 'B · ECHO', asr: 'route', gestures: false, tip: 'PHANTOM × ECHO: the selected speaker\'s extracted utterances go to ECHO' },
  C: { label: 'C · GESTURE', asr: 'route', gestures: true, tip: 'PHANTOM × ECHO × KINETIC: point at a face (or raise an open palm beside your own) to choose who ECHO hears' },
  D: { label: 'D · COMPARE', asr: 'compare', gestures: false, tip: 'ASR A/B: the extracted utterance and the raw microphone over the same span are both transcribed; nothing is routed or executed' },
};
const VIEWS = ['studio', 'stage', 'gesture', 'audio', 'echo', 'attention', 'split', 'compare', 'telemetry'] as const;
const LC_COLOR: Dict = { IDLE: '#EAECE7', LISTENING: '#D7FF38', EXTRACTING: '#5AF2C8', TRANSCRIBING: '#76B8FF', THINKING: '#C3AEFF',
  RESPONDING: '#FF9F5A', ACTION_EXECUTING: '#FF7AC6', TARGET_UNCERTAIN: '#FF6464', DEGRADED: '#FF6464' };
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const SR = 16000, RING = SR * 8;

const DEFAULT_ASR = 'whisper-small';  // see backend/fusion/session.py DEFAULT_ASR_BACKEND

export function fusionStudio(params: URLSearchParams): Page {
  const root = h('div', { class: 'page fusion' });
  let ws: WebSocket | null = null, stream: MediaStream | null = null, ctx: AudioContext | null = null, worklet: AudioWorkletNode | null = null;
  let running = false, captureStartCtx = 0, captureStarted = false, raf = 0, frameTimer = 0;
  let faces: Face[] = [], frameSize: [number, number] = [640, 360];
  let preset = localStorage.getItem('phantom.fusion.preset') || 'STABLE';
  let mode = localStorage.getItem('phantom.fusion.mode') || 'B';
  let view = (VIEWS as readonly string[]).includes(params.get('view') || '') ? params.get('view')! : 'studio';
  let mirror = localStorage.getItem('phantom.fusion.mirror') === '1';
  let hearOriginal = false, halfDuplex = true, requireVoice = false;
  let asrBackend = localStorage.getItem('phantom.fusion.asr') || DEFAULT_ASR;
  let diagOn = false, discordOn = false, diagInfo: Dict = {}, lastReplay: Dict | null = null;
  let attention: Dict = { track: null, state: 'NONE', epoch: 0 }, lifecycle: [string, string] = ['IDLE', 'not running'];
  let echo: Dict = {}, gesture: Dict = { state: 'OFF', hands: [] }, voice: Dict | null = null, enrollment: Dict = { enrolled: [] };
  let status: Dict = {}, fusionStats: Dict = {}, serverRss: number | null = null;
  let capturing: Dict | null = null, interim: Dict | null = null, lastResult: Dict | null = null, lastCompare: Dict | null = null;
  const results: Dict[] = [];
  const gains = new Map<string, GainNode>();
  let master: GainNode | null = null;
  let nextPlay = 0, lastEndSample = -1, lead = 0.06, underruns = 0, cleanSince = 0, deepRuns = 0, catchups = 0;
  const e2e: number[] = [];
  const rawRing = new Float32Array(RING), extRing = new Float32Array(RING);
  let rawEnd = 0, extEnd = 0;
  const epochMarks: { at: number; epoch: number }[] = [];
  let lastEpochSeen = -1;
  let hits: { id: number; x: number; y: number; w: number; h: number }[] = [];
  let endTimer = 0;
  const lastBox = new Map<number, { box: number[]; t: number }>();
  const queued: { src: AudioBufferSourceNode; start: number; end: number }[] = [];
  const diag = { audioSent: 0, framesSent: 0, chunks: 0 };
  (window as unknown as { __phantomFusionDiag: unknown }).__phantomFusionDiag = { diag, e2e, get lead() { return lead; }, get underruns() { return underruns; }, get catchups() { return catchups; } };

  // ---------------------------------------------------------------- elements
  const video = h('video', { playsinline: true, muted: true, autoplay: true }) as HTMLVideoElement;
  const overlay = h('canvas', { class: 'f-ovl' }) as HTMLCanvasElement;
  const badge = h('div', { class: 'live-badge' }, 'CAMERA OFF');
  const lcChip = h('div', { class: 'f-lc' }, 'IDLE');
  const grab = document.createElement('canvas');
  const camSel = h('select', { class: 'input', 'aria-label': 'Camera' }) as HTMLSelectElement;
  const micSel = h('select', { class: 'input', 'aria-label': 'Microphone' }) as HTMLSelectElement;
  const outSel = h('select', { class: 'input', 'aria-label': 'Output device' }) as HTMLSelectElement;
  const startBtn = h('button', { class: 'btn primary big', onclick: () => (running ? stop() : void start()) }, 'START');
  const endBtn = h('button', { class: 'btn danger', title: 'Stop capture, clear the selection, enrolled voice references and transcripts, and tell ECHO the session is over', onclick: () => endSession() }, 'END SESSION');
  const modeSeg = h('div', { class: 'seg' }), presetSeg = h('div', { class: 'seg' }), viewSel = h('select', { class: 'input', 'aria-label': 'View' }) as HTMLSelectElement;
  const origBtn = h('button', { class: 'btn small', onclick: () => { hearOriginal = !hearOriginal; applyGains(); origBtn.classList.toggle('on', hearOriginal); } }, 'HEAR ORIGINAL');
  const mirrorBtn = h('button', { class: `btn small ${mirror ? 'on' : ''}`, title: 'Mirror the preview only. Selection and gestures always use the camera\'s own coordinates.', onclick: () => { mirror = !mirror; localStorage.setItem('phantom.fusion.mirror', mirror ? '1' : '0'); mirrorBtn.classList.toggle('on', mirror); video.classList.toggle('mirrored', mirror); } }, 'MIRROR PREVIEW');
  const hdBtn = h('button', { class: 'btn small on', title: 'Half-duplex: speech captured while ECHO is talking (plus 300 ms) is discarded, so ECHO never hears its own reply. Turn off only with headphones on every output.', onclick: () => { halfDuplex = !halfDuplex; hdBtn.classList.toggle('on', halfDuplex); sendFusion({ half_duplex: halfDuplex }); } }, 'HALF-DUPLEX');
  const asrSel = h('select', { class: 'input', 'aria-label': 'Speech recognition', title: 'Which of ECHO\'s installed speech recognisers transcribes the selected person (ECHO\'s own push-to-talk is unaffected)',
    onchange: () => { asrBackend = asrSel.value; localStorage.setItem('phantom.fusion.asr', asrBackend); sendFusion({ asr_backend: asrBackend }); renderEcho(); } }) as HTMLSelectElement;
  const diagBtn = h('button', { class: 'btn small', title: 'Diagnostic recording: saves each utterance (the exact audio sent to speech recognition, the raw microphone over the same span, transcript, ECHO decision) to data/diagnostics on this computer. Off by default; END SESSION switches it off.',
    onclick: () => {
      if (!diagOn && !confirm('Diagnostics saves each utterance\'s audio (the selected person and the raw microphone, so every voice in the room) to data/diagnostics on this computer until you delete it. Only record people who have agreed. Start recording?')) return;
      diagOn = !diagOn; diagBtn.classList.toggle('on', diagOn); diagBtn.classList.toggle('rec', diagOn); sendFusion({ diagnostics: diagOn });
    } }, 'DIAGNOSTICS');
  const discordBtn = h('button', { class: 'btn small', title: 'Allow voice commands from Fusion to add Discord alerts to ECHO watch rules. Off for the demo: rules alert on this computer only.',
    onclick: () => { discordOn = !discordOn; discordBtn.classList.toggle('on', discordOn); sendFusion({ discord_alerts: discordOn }); } }, 'DISCORD ALERTS');
  const replayBtn = h('button', { class: 'btn small', title: 'Transcribe the last saved diagnostic utterance (and its raw microphone) with every installed speech model. Nothing is routed.',
    onclick: () => { if (!ws || ws.readyState !== WebSocket.OPEN) { warn('Start the session first (the replay runs on the server).'); return; } ws.send(JSON.stringify({ type: 'diag_replay' })); toast('Replaying the last saved utterance through every speech model…', 'ok'); } }, 'REPLAY LAST (ALL ASR)');
  const waveRaw = h('canvas', { class: 'f-wave' }) as HTMLCanvasElement;
  const waveExt = h('canvas', { class: 'f-wave' }) as HTMLCanvasElement;
  const attnEl = h('div', { class: 'f-attn' }), gestEl = h('div', { class: 'f-gest' }), enrollEl = h('div', { class: 'f-enroll' });
  const echoEl = h('div', { class: 'f-echo' }), compareEl = h('div', { class: 'f-compare' }), metricsEl = h('div', { class: 'metrics f-metrics' });
  const warnEl = h('div', { class: 'stack f-warn' });
  video.classList.toggle('mirrored', mirror);

  const panel = (cls: string, title: string, tag: string, ...body: (Node | string)[]) =>
    h('div', { class: `panel dark f-panel ${cls}` }, h('div', { class: 'panel-head' }, h('h2', null, title), h('span', { class: 'tag' }, tag)), h('div', { class: 'panel-body' }, ...body));

  const stagePanel = h('div', { class: 'panel dark f-panel p-stage' },
    h('div', { class: 'panel-head' }, h('h2', null, 'Live perception'), h('span', { class: 'tag' }, 'click a face · keys 1–6 · 0 clears')),
    h('div', { class: 'live-stage f-stage' }, video, overlay, badge, lcChip),
    h('div', { class: 'live-ctl' }, startBtn, endBtn, h('span', { class: 'mono lbl' }, 'MODE'), modeSeg, h('span', { class: 'mono lbl' }, 'TIMING'), presetSeg),
    h('div', { class: 'live-ctl' }, origBtn, mirrorBtn, hdBtn,
      h('div', { class: 'field' }, h('label', null, 'Camera'), camSel), h('div', { class: 'field' }, h('label', null, 'Microphone'), micSel),
      h('div', { class: 'field' }, h('label', null, 'Output'), outSel), h('div', { class: 'field' }, h('label', null, 'View'), viewSel)),
    h('div', { class: 'live-ctl' }, h('div', { class: 'field' }, h('label', null, 'Speech recognition'), asrSel), diagBtn, discordBtn));
  const audioPanel = panel('p-audio', 'Selective audio', 'real samples · aligned by capture time',
    h('div', { class: 'f-wlabel mono' }, 'RAW MICROPHONE (everyone)'), waveRaw,
    h('div', { class: 'f-wlabel mono' }, 'PHANTOM OUTPUT (selected face only)'), waveExt);
  const attnPanel = panel('p-attn', 'Attention control', 'selection is routing, not authentication', attnEl, gestEl, enrollEl);
  const echoPanel = panel('p-echo', 'ECHO intelligence', 'what ECHO heard, decided and did', echoEl);
  const comparePanel = panel('p-compare', 'ASR A/B', 'mode D · transcribed only, never routed', compareEl, h('div', { class: 'live-ctl' }, replayBtn));
  const telePanel = h('div', { class: 'p-tele' }, metricsEl);

  const exitBtn = h('button', { class: 'btn small f-exit', title: 'Back to the full studio (the recording frame is everything inside the 9:16 box)', onclick: () => { view = 'studio'; viewSel.value = view; applyView(); } }, '✕ STUDIO');
  root.append(exitBtn,
    h('div', { class: 'page-title f-title' }, h('h1', null, 'Fusion Studio'),
      h('span', { class: 'sub' }, 'PHANTOM × ECHO × KINETIC · programmable attention · all inference on this machine · buffered, not zero-latency')),
    h('div', { class: 'f-grid' }, stagePanel, audioPanel, attnPanel, echoPanel, comparePanel, telePanel, warnEl),
    h('div', { class: 'notice f-note', style: 'margin-top:16px' }, h('b', null, 'Headphones for PHANTOM\'s output'),
      h('span', null, 'PHANTOM plays the extracted voice; through speakers it would feed back into the microphone. ECHO\'s own replies are handled by half-duplex. Selecting a person decides whose speech ECHO listens to; it does not identify or authorise anyone.')));

  // ---------------------------------------------------------------- controls
  function renderModes() {
    clear(modeSeg);
    Object.entries(MODES).forEach(([k, m]) => modeSeg.append(h('button', { class: k === mode ? 'on' : '', title: m.tip, onclick: () => {
      mode = k; localStorage.setItem('phantom.fusion.mode', k); renderModes(); sendFusion({ asr: m.asr, gestures: m.gestures }); renderAll();
    } }, m.label)));
  }
  function renderPresets() {
    clear(presetSeg);
    Object.entries(PRESETS).forEach(([k, p]) => presetSeg.append(h('button', { class: k === preset ? 'on' : '', title: p.tip, onclick: () => {
      const ctxChanged = PRESETS[preset].context !== p.context;
      preset = k; localStorage.setItem('phantom.fusion.preset', k); renderPresets();
      if (ws?.readyState === 1) {
        ws.send(JSON.stringify({ type: 'timing', hop_ms: p.hop, guard_ms: p.guard }));
        if (ctxChanged) ws.send(JSON.stringify({ type: 'context', seconds: p.context }));
      }
    } }, k)));
  }
  VIEWS.forEach((v) => viewSel.append(h('option', { value: v }, v === 'studio' ? 'Studio (all panels)' : `Recording 9:16 · ${v}`)));
  viewSel.value = view;
  viewSel.onchange = () => { view = viewSel.value; applyView(); };
  function applyView() {
    VIEWS.forEach((v) => root.classList.toggle(`view-${v}`, v === view));
    root.classList.toggle('f-prod', view !== 'studio');
    document.querySelector('.shell')?.classList.toggle('fusion-prod', view !== 'studio');
  }
  renderModes(); renderPresets(); applyView();

  function sendFusion(o: Dict) { if (ws?.readyState === 1) ws.send(JSON.stringify({ type: 'fusion', ...o })); }
  function select(track: number | null, method: string) {
    if (ws?.readyState !== 1) return;
    ws.send(JSON.stringify({ type: 'select', track, method }));
  }

  async function listDevices() {
    const devs = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    const fill = (sel: HTMLSelectElement, kind: string, label: string) => {
      const cur = sel.value; clear(sel);
      devs.filter((d) => d.kind === kind).forEach((d, i) => sel.append(h('option', { value: d.deviceId }, d.label || `${label} ${i + 1}`)));
      if (cur) sel.value = cur;
    };
    fill(camSel, 'videoinput', 'Camera'); fill(micSel, 'audioinput', 'Microphone'); fill(outSel, 'audiooutput', 'Output');
    if (!outSel.options.length) outSel.append(h('option', { value: '' }, 'System default'));
  }
  void listDevices();
  const onDeviceChange = () => {
    void listDevices();
    if (running && stream?.getTracks().some((t) => t.readyState === 'ended')) { warn('A capture device disconnected. Processing stopped; press START again.', 'err'); stop(); }
  };
  navigator.mediaDevices?.addEventListener?.('devicechange', onDeviceChange);
  outSel.onchange = async () => { const c = ctx as AudioContext & { setSinkId?: (id: string) => Promise<void> }; if (c?.setSinkId) await c.setSinkId(outSel.value).catch((e: Error) => toast(e.message, 'err')); };

  function warn(msg: string, kind: 'warn' | 'err' = 'warn') {
    warnEl.prepend(h('div', { class: `notice ${kind}` }, h('b', null, kind === 'err' ? 'Error' : 'Warning'), h('span', null, msg)));
    while (warnEl.childElementCount > 3) warnEl.lastElementChild?.remove();
  }

  // ---------------------------------------------------------------- capture
  async function start() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { deviceId: camSel.value ? { exact: camSel.value } : undefined, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
        audio: { deviceId: micSel.value ? { exact: micSel.value } : undefined, echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      });
    } catch (e) {
      warn(`Camera/microphone permission was refused or the device is busy (${(e as Error).name}).`, 'err');
      return;
    }
    await listDevices();
    video.srcObject = stream;
    ctx = new AudioContext({ sampleRate: SR, latencyHint: 'interactive' });
    const c = ctx as AudioContext & { setSinkId?: (id: string) => Promise<void> };
    if (outSel.value && outSel.value !== 'default' && c.setSinkId) await c.setSinkId(outSel.value).catch(() => undefined);
    await ctx.audioWorklet.addModule('/capture-worklet.js');
    const src = ctx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
    worklet = new AudioWorkletNode(ctx, 'phantom-capture');
    const sink = ctx.createGain(); sink.gain.value = 0;
    src.connect(worklet); worklet.connect(sink); sink.connect(ctx.destination);
    master = ctx.createGain();
    const lim = ctx.createDynamicsCompressor();
    lim.threshold.value = -1; lim.knee.value = 0; lim.ratio.value = 20; lim.attack.value = 0.002; lim.release.value = 0.15;
    master.connect(lim); lim.connect(ctx.destination);
    gains.clear(); e2e.length = 0; underruns = 0; lead = 0.06; cleanSince = performance.now(); lastEndSample = -1; nextPlay = 0;
    faces = []; rawRing.fill(0); extRing.fill(0); rawEnd = extEnd = 0; epochMarks.length = 0; lastEpochSeen = -1;
    ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/fusion`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      const p = PRESETS[preset], m = MODES[mode];
      ws!.send(JSON.stringify({ type: 'fusion', asr: m.asr, gestures: m.gestures, half_duplex: halfDuplex, require_voice_match: requireVoice,
        asr_backend: asrBackend, diagnostics: diagOn, discord_alerts: discordOn }));
      ws!.send(JSON.stringify({ type: 'start', mode: 'SELECTED', device: prefs.device(), context: p.context, hop_ms: p.hop, guard_ms: p.guard }));
    };
    ws.onmessage = (ev) => onMessage(ev.data);
    ws.onclose = (ev) => {
      if (ev.code === 1013) warn('The live engine is in use by another tab, or the previous session is still stopping. Close other Live/Fusion tabs, wait a few seconds and press START again.', 'err');
      if (running) { if (ev.code !== 1013) warn('Connection to the PHANTOM server closed. Processing stopped.', 'err'); stop(); }
    };
    worklet.port.onmessage = (ev) => {
      const d = ev.data;
      if (d.type === 'start') { captureStartCtx = d.startFrame / d.sampleRate; captureStarted = true; }
      if (d.type === 'pcm') {
        writeRing(rawRing, d.start, d.pcm); rawEnd = d.start + d.pcm.length;
        if (ws?.readyState === 1 && running) {
          diag.audioSent++;
          const buf = new ArrayBuffer(16 + d.pcm.byteLength), dv = new DataView(buf);
          dv.setUint8(0, 1); dv.setFloat64(8, d.start, true); new Float32Array(buf, 16).set(d.pcm);
          ws.send(buf);
        }
      }
    };
    running = true;
    const t0 = ctx.currentTime;
    window.setTimeout(() => { if (running && ctx && ctx.currentTime - t0 < 0.5) warn('The audio output device is not running, so the microphone is not being read. Choose another output or reload.', 'err'); }, 1500);
    startBtn.textContent = 'STOP'; startBtn.classList.replace('primary', 'danger');
    badge.textContent = 'STARTING…'; badge.classList.add('on');
    startFrames();
    raf = requestAnimationFrame(draw);
  }

  function stop() {
    running = false; captureStarted = false;
    if (ws?.readyState === 1) ws.send(JSON.stringify({ type: 'stop' }));
    ws?.close(); ws = null;
    stream?.getTracks().forEach((t) => t.stop()); stream = null;
    video.srcObject = null;
    void ctx?.close(); ctx = null; worklet = null;
    clearTimeout(frameTimer); cancelAnimationFrame(raf);
    startBtn.textContent = 'START'; startBtn.classList.replace('danger', 'primary');
    badge.textContent = 'CAMERA OFF'; badge.classList.remove('on');
    lifecycle = ['IDLE', 'not running']; gesture = { state: 'OFF', hands: [] };
    fitCanvas(overlay).clearRect(0, 0, overlay.width, overlay.height);
    renderAll();
  }

  function endSession() {
    if (ws?.readyState === 1) ws.send(JSON.stringify({ type: 'end_session' }));
    results.length = 0; lastResult = null; interim = null; capturing = null; voice = null; lastCompare = null;
    enrollment = { enrolled: [] }; attention = { track: null, state: 'NONE', epoch: 0 };
    rawRing.fill(0); extRing.fill(0);
    // stop the camera and microphone now; keep the socket open until the server confirms what it cleared
    stream?.getTracks().forEach((t) => t.stop());
    endTimer = window.setTimeout(() => { if (running) stop(); }, 4000);
    renderAll();
  }

  function audioClockMs(perfMs: number): number {
    if (!ctx) return 0;
    const ts = ctx.getOutputTimestamp();
    const ctxTime = (ts.contextTime ?? ctx.currentTime) + (perfMs - (ts.performanceTime ?? performance.now())) / 1000;
    return (ctxTime - captureStartCtx) * 1000;
  }
  function startFrames() {
    let last = 0, warned = false;
    const v = video as HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, meta: { captureTime?: number }) => void) => number };
    const send = (perf: number) => {
      if (!running || !ws || ws.readyState !== 1 || !video.videoWidth || !captureStarted) return;
      if (perf - last < 38) return;
      last = perf;
      const w = 640, hh = Math.round((video.videoHeight / video.videoWidth) * w);
      grab.width = w; grab.height = hh;
      grab.getContext('2d')!.drawImage(video, 0, 0, w, hh);
      frameSize = [w, hh];
      const t = audioClockMs(perf);
      grab.toBlob(async (b) => {
        if (!b || !ws || ws.readyState !== 1) return;
        const jpg = new Uint8Array(await b.arrayBuffer());
        const buf = new ArrayBuffer(16 + jpg.byteLength), dv = new DataView(buf);
        dv.setUint8(0, 2); dv.setFloat64(8, t, true); new Uint8Array(buf, 16).set(jpg);
        if (ws.bufferedAmount < 2_000_000) { ws.send(buf); diag.framesSent++; }
      }, 'image/jpeg', 0.75);
    };
    const stamp = (meta: { captureTime?: number }) => {
      if (meta.captureTime == null && !warned) { warned = true; warn('This browser does not report camera capture times; frames are stamped on arrival (slightly late), which hurts extraction. Chrome reports them.'); }
      return meta.captureTime ?? performance.now();
    };
    if (v.requestVideoFrameCallback) {
      const loop = (_n: number, meta: { captureTime?: number }) => { send(stamp(meta)); if (running) v.requestVideoFrameCallback!(loop); };
      v.requestVideoFrameCallback(loop);
    } else {
      const tick = () => { send(stamp({})); if (running) frameTimer = window.setTimeout(tick, 20); };
      tick();
    }
  }

  // ---------------------------------------------------------------- messages
  function onMessage(data: string | ArrayBuffer) {
    if (typeof data !== 'string') return onAudio(data);
    const m = JSON.parse(data);
    switch (m.type) {
      case 'tracks': {
        // a face missed by the detector in one frame keeps its last box for 0.5 s, so it stays clickable
        const now = performance.now();
        for (const f of m.faces as Face[]) if (f.box) lastBox.set(f.id, { box: f.box, t: now });
        faces = (m.faces as Face[]).map((f) => (f.box ? f : { ...f, box: (lastBox.get(f.id) && now - lastBox.get(f.id)!.t < 500) ? lastBox.get(f.id)!.box : null }));
        frameSize = m.frame; break;
      }
      case 'status': status = m; renderMetrics(); break;
      case 'started': badge.textContent = `LIVE · ${String(m.device).toUpperCase()} · ${m.hop_ms}/${m.guard_ms} ms · ${m.context_s} s`; toast('Running. Click a face (or point at one in mode C).', 'ok'); break;
      case 'attention': attention = m; renderAttention(); renderEnroll(); break;
      case 'selected': break;
      case 'lifecycle': lifecycle = [m.state, m.reason]; renderLifecycle(); break;
      case 'utterance':
        if (m.status === 'capturing') { capturing = m; interim = null; }
        else if (m.status === 'final') capturing = { ...m, finalised: true };
        else if (m.status === 'discarded' || m.status === 'dropped') { capturing = null; results.unshift({ uid: m.uid, dropped: true, reason: m.reason, epoch: m.epoch, track: m.track }); results.length = Math.min(results.length, 10); }
        renderEcho(); break;
      case 'interim': if (capturing && m.uid === capturing.uid) { interim = m; renderEcho(); } break;
      case 'echo_result': lastResult = m; capturing = null; interim = null; results.unshift(m); results.length = Math.min(results.length, 10); renderEcho(); break;
      case 'echo_state': echo = m; renderAsrSel(); renderEcho(); break;
      case 'gesture': gesture = m; renderGesture(); break;
      case 'voice': voice = m; renderEnroll(); break;
      case 'enrollment':
        if (m.enrolled) enrollment = m;
        if (m.state === 'recording') toast(`Recording ${m.seconds} s from the microphone: only face #${m.track} should speak.`, 'ok', 5000);
        if (m.state === 'failed') warn(`Enrollment failed: ${m.reason}`);
        if (m.state === 'done') toast(`Face #${m.track} enrolled (${m.speech_s} s of speech, kept in memory only).`, 'ok');
        renderEnroll(); break;
      case 'fusion_state':
        fusionStats = m.stats || {}; if (m.enrollment) enrollment = m.enrollment; if (m.diagnostics) diagInfo = m.diagnostics;
        if (m.attention && m.attention.epoch !== attention.epoch) { attention = m.attention; renderAttention(); }
        renderMetrics(); break;
      case 'asr_compare': lastCompare = m; renderCompare(); break;
      case 'diag_replay': if (m.state === 'failed') warn(m.reason); else if (m.state === 'done') { lastReplay = m; renderCompare(); } break;
      case 'asr_backend':
        if (m.error) warn(`Speech model: ${m.error}`); else toast(`Speech model ready: ${m.selected}`, 'ok');
        if (m.asr_backends) { echo = { ...echo, asr_backends: m.asr_backends }; renderAsrSel(); renderEcho(); } break;
      case 'session_ended': diagOn = false; diagBtn.classList.remove('on', 'rec'); if (m.diagnostics_saved_to) toast(`Diagnostics stopped. Saved in ${m.diagnostics_saved_to}`, 'ok', 8000);
        clearTimeout(endTimer); window.setTimeout(() => { if (running) stop(); }, 50); toast(`Session ended. Cleared: ${m.cleared.join(', ')}${m.echo_notified ? '' : ' (ECHO was not reachable to be told)'}.`, 'ok', 6000); break;
      case 'warning': warn(m.message); break;
      case 'error': warn(m.message, 'err'); break;
    }
  }

  function writeRing(ring: Float32Array, start: number, x: Float32Array) {
    for (let i = 0; i < x.length; i++) ring[(start + i) % RING] = x[i];
  }

  function onAudio(data: ArrayBuffer) {
    if (!ctx) return;
    const dv = new DataView(data), hl = dv.getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, hl)));
    const n: number = header.n, streams: string[] = header.streams, off = 4 + hl;
    diag.chunks++;
    // adaptive playback lead: start small, grow on underruns, shrink slowly after 20 s without one
    const now = ctx.currentTime, contiguous = header.start === lastEndSample;
    let T = contiguous ? nextPlay : now + lead;
    if (contiguous && T < now + 0.01) { underruns++; lead = Math.min(0.3, lead + 0.03); cleanSince = performance.now(); T = now + lead; deepRuns = 0; }
    else if (contiguous && T - now > lead + 0.12) {
      // catch-up: chained scheduling keeps whatever delay the first chunks had (a slow first window, a stall).
      // If the queue stays deeper than the lead plus 120 ms for 3 chunks, cut back to the lead (one audible skip).
      if (++deepRuns >= 3) {
        const cut = now + lead;
        for (const q of queued) if (q.end > cut) { try { q.src.stop(Math.max(cut, q.start)); } catch { /* already stopped */ } }
        T = cut; deepRuns = 0; catchups++;
      }
    } else deepRuns = 0;
    if (performance.now() - cleanSince > 20000 && lead > 0.06) { lead = Math.max(0.06, lead - 0.01); cleanSince = performance.now(); }
    lastEndSample = header.start + n; nextPlay = T + n / SR;
    while (queued.length && queued[0].end < now) queued.shift();
    const sel = attention.track != null ? String(attention.track) : null;
    if (header.epoch !== lastEpochSeen) { epochMarks.push({ at: header.start, epoch: header.epoch }); lastEpochSeen = header.epoch; if (epochMarks.length > 8) epochMarks.shift(); }
    streams.forEach((key, i) => {
      const i16 = new Int16Array(data.slice(off + i * n * 2, off + (i + 1) * n * 2));
      const f = new Float32Array(n);
      for (let k = 0; k < n; k++) f[k] = i16[k] / 32767;
      if (key === sel) { writeRing(extRing, header.start, f); extEnd = header.start + n; }
      const buf = ctx!.createBuffer(1, n, SR); buf.copyToChannel(f, 0);
      const s = ctx!.createBufferSource(); s.buffer = buf; s.connect(ensureGain(key)); s.start(T);
      queued.push({ src: s, start: T, end: T + n / SR });
    });
    if (sel && !streams.includes(sel)) { // selected face produced no output this hop (not visible): record silence honestly
      writeRing(extRing, header.start, new Float32Array(n)); extEnd = header.start + n;
    }
    const lat = (T - (captureStartCtx + header.start / SR)) + ((ctx as any).outputLatency || ctx.baseLatency || 0);
    e2e.push(lat * 1000); if (e2e.length > 60) e2e.shift();
  }
  function ensureGain(key: string): GainNode {
    let g = gains.get(key);
    if (!g && ctx && master) { g = ctx.createGain(); g.connect(master); gains.set(key, g); applyGains(); }
    return g!;
  }
  function applyGains() {
    if (!ctx) return;
    for (const [k, g] of gains) {
      const v = k === 'mix' ? (hearOriginal ? 1 : 0) : (!hearOriginal && String(attention.track) === k ? 1 : 0);
      g.gain.setTargetAtTime(v, ctx.currentTime, 0.012);
    }
  }

  // ---------------------------------------------------------------- selection input
  overlay.addEventListener('click', (e) => {
    const r = overlay.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = hits.find((b) => x >= b.x && x <= b.x + b.w && y >= b.y - 26 && y <= b.y + b.h);
    if (!hit) return;
    select(attention.track === hit.id ? null : hit.id, 'mouse');
  });
  const onKey = (e: KeyboardEvent) => {
    if (!running || (e.target as HTMLElement)?.closest('input,select,textarea')) return;
    if (e.key === '0' || e.key === 'Escape') { select(null, 'keyboard'); return; }
    const k = Number(e.key);
    if (k >= 1 && k <= 6) {
      const order = [...hits].sort((a, b) => a.x - b.x);  // left to right as shown on screen
      if (order[k - 1]) select(order[k - 1].id, 'keyboard');
    }
  };
  window.addEventListener('keydown', onKey);

  // ---------------------------------------------------------------- drawing
  function draw() {
    const c = fitCanvas(overlay), cw = overlay.clientWidth, ch = overlay.clientHeight;
    c.clearRect(0, 0, cw, ch);
    hits = [];
    if (video.videoWidth) {
      const cover = root.classList.contains('f-prod');  // recording views crop the camera (object-fit: cover)
      const s = cover ? Math.max(cw / video.videoWidth, ch / video.videoHeight) : Math.min(cw / video.videoWidth, ch / video.videoHeight);
      const ox = (cw - video.videoWidth * s) / 2, oy = (ch - video.videoHeight * s) / 2, k = (video.videoWidth / frameSize[0]) * s;
      const X = (x: number) => ox + (mirror ? frameSize[0] - x : x) * k, Y = (y: number) => oy + y * k;
      for (const f of faces) {
        if (!f.box) continue;
        const sel = attention.track === f.id, cand = gesture.candidate === f.id && !sel;
        const color = sel ? (attention.state === 'TARGET_UNCERTAIN' ? '#FF6464' : '#D7FF38') : cand ? '#76B8FF' : '#EAECE7';
        const [x0, y0, x1, y1] = f.box;
        const x = Math.min(X(x0), X(x1)), y = Y(y0), w = Math.abs(X(x1) - X(x0)), hh = (y1 - y0) * k;
        c.lineWidth = sel ? 5 : 3; c.strokeStyle = '#181818'; c.strokeRect(x - 3, y - 3, w + 6, hh + 6);
        c.strokeStyle = color; if (!sel) c.setLineDash([8, 6]); c.strokeRect(x, y, w, hh); c.setLineDash([]);
        if (f.lips) { c.beginPath(); f.lips.forEach(([lx, ly], i) => (i ? c.lineTo(X(lx), Y(ly)) : c.moveTo(X(lx), Y(ly)))); c.closePath(); c.lineWidth = 2; c.strokeStyle = color; c.stroke(); }
        if (cand && gesture.progress > 0) { // gesture dwell ring
          c.beginPath(); c.arc(x + w / 2, y + hh / 2, Math.max(w, hh) * 0.7, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * gesture.progress);
          c.lineWidth = 6; c.strokeStyle = '#76B8FF'; c.stroke();
        }
        const label = sel ? `#${f.id} · LISTENING · ${attention.state === 'TARGET_UNCERTAIN' ? 'UNCERTAIN' : f.status}` : cand ? `#${f.id} · ${gesture.state}` : `#${f.id}`;
        c.font = '800 13px Poppins, sans-serif';
        const tw = c.measureText(label).width + 12;
        const lx = Math.max(3, Math.min(x, cw - tw - 6)), ly = Math.max(27, y);  // keep the label inside the view
        c.fillStyle = '#181818'; c.fillRect(lx - 3, ly - 27, tw + 4, 22);
        c.fillStyle = color; c.fillRect(lx - 1, ly - 25, tw, 18);
        c.fillStyle = '#181818'; c.fillText(label, lx + 5, ly - 11);
        hits.push({ id: f.id, x, y, w, h: hh });
      }
      for (const hand of gesture.hands || []) {
        c.lineWidth = 3; c.strokeStyle = '#76B8FF';
        for (const [a, b] of HAND_EDGES) { c.beginPath(); c.moveTo(X(hand[a][0]), Y(hand[a][1])); c.lineTo(X(hand[b][0]), Y(hand[b][1])); c.stroke(); }
        if (gesture.gesture === 'POINT') { // the ray the selector actually uses: index knuckle → fingertip, extended
          const [ax, ay] = hand[5], [bx, by] = hand[8], dx = bx - ax, dy = by - ay, L = Math.hypot(dx, dy) || 1;
          c.setLineDash([6, 6]); c.beginPath(); c.moveTo(X(bx), Y(by)); c.lineTo(X(bx + (dx / L) * 900), Y(by + (dy / L) * 900)); c.stroke(); c.setLineDash([]);
        }
      }
    }
    drawWave(waveRaw, rawRing, '#EAECE7', 'raw');
    drawWave(waveExt, extRing, '#D7FF38', 'ext');
    raf = requestAnimationFrame(draw);
  }

  function drawWave(cv: HTMLCanvasElement, ring: Float32Array, color: string, kind: string) {
    const c = fitCanvas(cv), w = cv.clientWidth, hh = cv.clientHeight;
    c.fillStyle = '#181818'; c.fillRect(0, 0, w, hh);
    const end = extEnd || rawEnd, span = SR * 4, start = end - span;
    if (end <= 0) { c.fillStyle = '#8b8d86'; c.font = '500 12px "IBM Plex Mono", monospace'; c.fillText('no audio yet', 10, hh / 2); return; }
    c.strokeStyle = '#2E2E2E'; c.beginPath(); c.moveTo(0, hh / 2); c.lineTo(w, hh / 2); c.stroke();
    c.fillStyle = color;
    const per = span / w;
    for (let px = 0; px < w; px++) {
      let mn = 0, mx = 0;
      const a = Math.floor(start + px * per), b = Math.floor(start + (px + 1) * per);
      if (b <= 0 || (kind === 'raw' && a > rawEnd)) continue;
      for (let i = Math.max(0, a); i < b; i += 4) { const v = ring[i % RING]; if (v < mn) mn = v; if (v > mx) mx = v; }
      const y0 = hh / 2 - Math.min(1, mx * 2.5) * hh / 2, y1 = hh / 2 - Math.max(-1, mn * 2.5) * hh / 2;
      c.fillRect(px, y0, 1, Math.max(1, y1 - y0));
    }
    if (kind === 'ext') for (const m of epochMarks) {
      if (m.at < start || m.at > end) continue;
      const x = ((m.at - start) / span) * w;
      c.fillStyle = '#FF6464'; c.fillRect(x, 0, 2, hh);
      c.font = '600 11px "IBM Plex Mono", monospace'; c.fillText(`epoch ${m.epoch}`, x + 4, 12);
    }
  }

  // ---------------------------------------------------------------- panels
  const kv = (k: string, v: Node | string, cls = '') => h('div', { class: `f-kv ${cls}` }, h('span', { class: 'k' }, k), h('span', { class: 'v' }, v));
  function chip(state: string) { return h('span', { class: 'f-chip', style: `background:${LC_COLOR[state] || '#EAECE7'}` }, state.replace(/_/g, ' ')); }

  function renderLifecycle() {
    lcChip.textContent = lifecycle[0].replace(/_/g, ' ');
    lcChip.style.background = LC_COLOR[lifecycle[0]] || '#EAECE7';
    lcChip.title = lifecycle[1];
    renderEcho();
  }
  function renderAttention() {
    clear(attnEl);
    const a = attention;
    attnEl.append(
      h('div', { class: 'f-big' }, a.track != null ? `FACE #${a.track}` : 'NOBODY SELECTED'),
      h('div', { class: 'f-row' }, chip(a.state === 'NONE' ? 'IDLE' : a.state), h('span', { class: 'mono f-reason' }, a.reason || '')),
      kv('Epoch', String(a.epoch ?? 0)), kv('Selected by', a.method || '—'),
      h('div', { class: 'f-hist mono' }, ...(a.history || []).slice(0, 5).map((x: Dict) =>
        h('div', null, `epoch ${x.epoch} · ${x.track == null ? 'cleared' : `face #${x.track}`} · ${x.method}${x.previous != null ? ` (was #${x.previous})` : ''}`))));
    applyGains();
  }
  function renderGesture() {
    clear(gestEl);
    if (mode !== 'C') { gestEl.append(h('div', { class: 'mono f-dim' }, 'Gestures are off (mode C turns them on).')); return; }
    const g = gesture;
    gestEl.append(h('div', { class: 'f-sub' }, 'GESTURE'),
      h('div', { class: 'f-row' }, h('span', { class: 'f-chip', style: `background:${g.state === 'SELECTED' ? '#D7FF38' : g.state === 'AMBIGUOUS' || g.state === 'UNAVAILABLE' || g.state === 'REJECTED' ? '#FF6464' : '#76B8FF'}` }, String(g.state || 'OFF').replace(/_/g, ' ')),
        h('span', { class: 'mono f-reason' }, g.reason || '')),
      h('div', { class: 'f-bar' }, h('i', { style: `width:${Math.round((g.progress || 0) * 100)}%` })),
      kv('Candidate', g.candidate != null ? `face #${g.candidate}` : '—'), kv('Cooldown', g.cooldown_s ? `${g.cooldown_s} s` : '—'),
      kv('Hand tracking', g.hand_ms != null ? `${g.hand_ms} ms / frame (CPU)` : '—'),
      h('div', { class: 'mono f-dim' }, 'Point at a face for 0.7 s, or hold an open palm beside your own face for 1 s.'));
  }
  const consent = h('input', { type: 'checkbox' }) as HTMLInputElement;
  const consentWho = h('span', null, 'the selected person');
  const rv = h('input', { type: 'checkbox' }) as HTMLInputElement;
  rv.onchange = () => { requireVoice = rv.checked; sendFusion({ require_voice_match: requireVoice }); };
  const enrollDyn = h('div');
  enrollEl.append(h('div', { class: 'f-sub' }, 'VOICE REFERENCE (optional, consent, memory only)'),
    h('label', { class: 'f-check mono' }, consent, ' ', consentWho, ' agrees to a 4 s voice reference, kept in memory and deleted on clear / end session'),
    h('div', { class: 'btn-row' },
      h('button', { class: 'btn small', onclick: () => {
        if (!consent.checked) { toast('Tick consent first.', 'err'); return; }
        if (attention.track == null) { toast('Select the person first.', 'err'); return; }
        if (ws?.readyState === 1) ws.send(JSON.stringify({ type: 'enroll', track: attention.track, seconds: 4 }));
        consent.checked = false;  // consent is per recording
      } }, 'ENROLL SELECTED (4 s, they speak alone)'),
      h('button', { class: 'btn small', onclick: () => { if (ws?.readyState === 1) ws.send(JSON.stringify({ type: 'clear_enrollment' })); } }, 'CLEAR ALL')),
    h('label', { class: 'f-check mono' }, rv, ' pause routing if the extracted voice matches another enrolled person better'),
    enrollDyn);
  function renderEnroll() {
    clear(enrollDyn);
    consentWho.textContent = attention.track != null ? `face #${attention.track}` : 'the selected person';
    rv.checked = requireVoice;
    enrollDyn.append(kv('Enrolled', (enrollment.enrolled || []).map((e: Dict) => `#${e.track} (${e.speech_s} s)`).join(', ') || 'nobody'));
    if (voice) {
      enrollDyn.append(h('div', { class: 'f-sims mono' },
        ...Object.entries(voice.similarity || {}).map(([t, s]) => h('div', null, `#${t}${Number(t) === voice!.selected ? ' (selected)' : ''}: ${Number(s).toFixed(2)}`)),
        h('div', { class: 'f-dim' }, voice.label), voice.conflict ? h('div', { class: 'f-warnline' }, voice.conflict) : null));
    }
  }
  function renderEcho() {
    clear(echoEl);
    const reach = echo.reachable;
    echoEl.append(h('div', { class: 'f-row' }, chip(lifecycle[0]), h('span', { class: 'mono f-reason' }, lifecycle[1])));
    if (MODES[mode].asr === 'off') echoEl.append(h('div', { class: 'mono f-dim' }, 'Mode A: speech recognition and ECHO are off.'));
    else if (reach === false) echoEl.append(h('div', { class: 'f-warnline mono' }, `ECHO is not reachable (${echo.error || 'no answer'}). Start it: cd project-echo && ./start.sh`));
    const be = (echo.asr_backends || []).find((b: Dict) => b.name === asrBackend);
    if (MODES[mode].asr !== 'off' && asrBackend === 'whisper-turbo') echoEl.append(h('div', { class: 'f-warnline mono' }, 'Whisper turbo shares the Apple GPU with Falcon. Measured in Chrome QA: playback p95 ~0.9 s → ~1.55 s, 6–7 underruns per 30 s. Best for Hindi; Whisper small (CPU) keeps listening smooth.'));
    if (MODES[mode].asr !== 'off' && preset === 'FAST') echoEl.append(h('div', { class: 'f-warnline mono' }, 'FAST timing raised speech recognition errors for every recogniser tested (GRID word error rate +0.04 to +0.72 vs STABLE). Use STABLE for ECHO commands; FAST is for listening.'));
    if (MODES[mode].asr !== 'off') echoEl.append(kv('Speech model', be ? `${be.label}${be.loaded ? '' : ' · loads on first use'}` : asrBackend),
      kv('Extraction', `Falcon (small, 47 MB) · ${PRESETS[preset].hop}/${PRESETS[preset].guard} ms · ${PRESETS[preset].context} s context`),
      ...(diagOn ? [h('div', { class: 'f-warnline mono' }, `● DIAGNOSTICS RECORDING · ${diagInfo.count ?? 0} saved${diagInfo.dir ? ` · ${diagInfo.dir}` : ''}`)] : []));
    if (capturing && !capturing.finalised) echoEl.append(h('div', { class: 'f-live mono' }, `● capturing face #${capturing.track} · epoch ${capturing.epoch}`));
    if (interim) echoEl.append(h('div', { class: 'f-interim' }, h('span', { class: 'mono f-dim' }, 'interim (may change): '), interim.text || '…'));
    const r = lastResult;
    if (r) {
      echoEl.append(h('div', { class: `f-result ${r.routed ? 'ok' : 'no'}` },
        h('div', { class: 'f-transcript' }, r.transcript ? `“${r.transcript}”` : '(no transcript)'),
        h('div', { class: 'f-row' }, h('span', { class: `badge ${r.routed ? 'lime' : 'red'}` }, r.routed ? 'ROUTED TO ECHO' : 'NOT ROUTED'),
          h('span', { class: 'mono f-reason' }, r.routed ? `face #${r.track} · epoch ${r.epoch}${r.stt_model ? ` · ${r.stt_model}` : ''}` : (r.reason || ''))),
        r.tool ? kv('Tool', `${r.tool} · ${r.ok ? 'executed' : 'not executed'}`) : r.routed ? kv('Tool', 'none chosen') : null,
        r.result && typeof r.result === 'object' && Object.keys(r.result).length ? kv('Result', JSON.stringify(r.result).slice(0, 220)) : null,
        r.reply ? kv('Reply', r.reply) : null,
        kv('Wake word', r.routed ? 'found' : /wake word/.test(r.reason || '') ? 'missing' : r.sent === false ? 'not checked (not sent)' : (r.transcript ? 'checked' : '—')),
        r.latency ? kv('Latency', `speech end → transcript ${r.latency.speech_end_to_transcript_ms ?? '—'} ms · ASR ${r.latency.asr_ms ?? '—'} ms · ECHO decision ${r.latency.echo_reasoning_ms ?? '—'} ms · speech end → result ${r.latency.speech_end_to_result_ms} ms (end-of-speech wait + extraction ${r.latency.extraction_and_end_of_speech_ms} ms)`) : null,
        r.trace?.length ? h('div', { class: 'f-trace mono' }, ...r.trace.map((s: Dict) => h('div', null, `${s.at_ms ?? ''} ms · ${s.step}${s.status && s.status !== 'done' ? ` (${s.status})` : ''}${s.text ? ` · “${s.text}”` : ''}${s.tool ? ` · ${s.tool}` : ''}${s.reason ? ` · ${s.reason}` : ''}`))) : null));
    }
    if (results.length > 1) echoEl.append(h('div', { class: 'f-sub' }, 'HISTORY'), h('div', { class: 'f-hist mono' }, ...results.slice(1, 7).map((x) =>
      h('div', null, x.dropped ? `✕ discarded · ${x.reason}` : `${x.routed ? '✓' : '✕'} #${x.track} e${x.epoch} · “${x.transcript || ''}” → ${x.tool || (x.routed ? 'no tool' : x.reason)}`))));
    if (reach) {
      const rules = echo.watch_rules || [];
      echoEl.append(h('div', { class: 'f-sub' }, 'ECHO WATCH RULES (live from ECHO)'),
        h('div', { class: 'f-hist mono' }, ...(rules.length ? rules.map((w: Dict) => h('div', null, `${w.name || w.target || 'rule'}${w.condition ? ` · ${w.condition}` : ''}`)) : [h('div', null, 'none')])),
        kv('Objects ECHO knows', (echo.objects || []).join(', ') || 'none'));
      if (echo.pending_confirmation) echoEl.append(h('div', { class: 'f-warnline mono' }, 'ECHO is waiting for a yes/no confirmation'));
    }
  }
  function compareRows(rows: Dict[]) {
    const label = (a: string) => (a === 'extracted' || a === 'asr_input' ? 'PHANTOM extracted' : 'raw microphone (all voices)');
    return h('div', { class: 'f-hist mono' }, ...rows.map((x) => h('div', { class: x.audio === 'extracted' || x.audio === 'asr_input' ? '' : 'f-dim' },
      `${x.backend} · ${label(x.audio)} · ${x.ms != null ? `${Math.round(x.ms)} ms` : ''} · “${x.text ?? x.error ?? '—'}”`)));
  }
  function renderCompare() {
    clear(compareEl);
    if (lastReplay) {
      const o = lastReplay.original || {};
      compareEl.append(h('div', { class: 'f-sub' }, `REPLAY of saved utterance ${lastReplay.uid} (face #${lastReplay.track} · epoch ${lastReplay.epoch})`),
        kv('Originally', `${o.stt_model || '—'}: “${o.transcript ?? ''}” → ${o.tool || o.reason || 'no tool'}`), compareRows(lastReplay.rows || []),
        h('div', { class: 'mono f-dim' }, lastReplay.note));
    }
    if (!lastCompare) { if (!lastReplay) compareEl.append(h('div', { class: 'mono f-dim' }, mode === 'D' ? 'Speak as the selected person; each utterance is transcribed by the selected speech model (and Whistle), from PHANTOM\'s output and from the raw microphone.' : 'Mode D shows extracted vs raw-microphone transcripts of the same utterance. REPLAY needs DIAGNOSTICS on.')); return; }
    const c = lastCompare;
    if (c.rows?.length) compareEl.append(h('div', { class: 'f-sub' }, `LAST UTTERANCE (face #${c.track})`), compareRows(c.rows), h('div', { class: 'mono f-dim' }, c.note));
    else compareEl.append(
      h('div', { class: 'f-sub' }, `EXTRACTED (face #${c.track})`), h('div', { class: 'f-transcript' }, c.extracted?.text ?? c.extracted?.error ?? '—'),
      h('div', { class: 'f-sub' }, 'RAW MICROPHONE (all voices, same span)'), h('div', { class: 'f-transcript dim' }, c.raw_mixture?.text ?? c.raw_mixture?.error ?? '—'),
      h('div', { class: 'mono f-dim' }, c.note));
  }
  function renderAsrSel() {
    const list: Dict[] = echo.asr_backends || [];
    const names = list.length ? list.map((b) => b.name) : [asrBackend];
    if (asrSel.options.length === names.length && [...asrSel.options].every((o, i) => o.value === names[i])) { asrSel.value = asrBackend; return; }
    clear(asrSel);
    for (const b of list.length ? list : [{ name: asrBackend, label: asrBackend }]) asrSel.append(h('option', { value: b.name }, `${b.name} · ${b.weight_mb ? `${b.weight_mb >= 1000 ? (b.weight_mb / 1000).toFixed(1) + ' GB' : b.weight_mb + ' MB'}` : ''}`));
    if (!names.includes(asrBackend)) { asrBackend = names.includes(DEFAULT_ASR) ? DEFAULT_ASR : names[0]; }
    asrSel.value = asrBackend;
  }
  function renderMetrics() {
    clear(metricsEl);
    const med = (a: number[]) => (a.length ? [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] : null);
    const hop = status.hop_ms ?? PRESETS[preset].hop, comp = status.hop_compute_ms_median;
    const floor = comp != null ? hop + (status.guard_ms ?? 80) + comp : null;
    metricsEl.append(
      mt('Device · timing', `${String(status.device || '—').toUpperCase()} · ${hop}/${status.guard_ms ?? '—'}`, `hop/guard ms · ${status.context_s ?? '—'} s context${status.hop_fallback ? ' · FELL BACK to 500 ms' : ''}`, status.hop_fallback ? 'violet' : ''),
      mt('Falcon window', status.infer_ms_median != null ? `${fmt.ms(status.infer_ms_median)} ms` : '—', `p95 ${fmt.ms(status.infer_ms_p95)} ms`, ''),
      mt('Compute per hop', comp != null ? `${fmt.ms(comp)} ms` : '—', `load ${comp != null ? Math.round((comp / hop) * 100) : '—'}% of the ${hop} ms hop`, comp != null && comp > 0.9 * hop ? 'violet' : ''),
      mt('Playback latency', e2e.length ? `${fmt.ms(med(e2e))} ms` : '—', `measured capture clock → speaker · lead ${Math.round(lead * 1000)} ms · excl. mic input`, 'blue'),
      mt('Engine floor', floor != null ? `${fmt.ms(floor)} ms` : '—', 'derived: hop + guard + compute (oldest sample of a chunk)', ''),
      mt('Switch → new voice', status.switch_ms_median != null ? `${fmt.ms(status.switch_ms_median)} ms` : '—', 'measured: selection → first chunk of the new face leaves the engine', ''),
      mt('Speech end → ECHO', fusionStats.speech_end_to_result_ms_median != null ? `${fusionStats.speech_end_to_result_ms_median} ms` : '—', `median, routed · → transcript ${fusionStats.speech_end_to_transcript_ms_median ?? '—'} ms · ASR ${fusionStats.asr_ms_median ?? '—'} ms (${asrBackend})`, ''),
      mt('Vision · hands', status.vision_ms_median != null ? `${fmt.ms(status.vision_ms_median)} · ${gesture.hand_ms ?? '—'} ms` : '—', `camera ${status.camera_fps ?? '—'} fps`, ''),
      mt('Dropped / skipped', `${status.video_dropped ?? 0} fr · ${status.skipped_windows ?? 0} win`, `audio gaps ${status.audio_gaps ?? 0} · underruns ${underruns} · catch-ups ${catchups}`, (status.skipped_windows || underruns) ? 'violet' : ''),
      mt('Backend RAM', serverRss != null ? `${Math.round(serverRss)} MB` : '—', `${status.windows ?? 0} windows · ${status.audio_seconds ?? 0} s audio`, ''));
  }
  function mt(k: string, v: string, n: string, cls: string) {
    return h('div', { class: `metric ${cls}` }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v), h('div', { class: 'n' }, n));
  }
  function renderAll() { renderAttention(); renderGesture(); renderEnroll(); renderLifecycle(); renderCompare(); renderMetrics(); }
  const rssTimer = window.setInterval(async () => { try { serverRss = (await api.status()).rss_mb; } catch { /* offline */ } if (running && ws?.readyState === 1) ws.send(JSON.stringify({ type: 'fusion_status' })); }, 3000);
  renderAll();

  return { el: root, dispose() {
    stop(); window.removeEventListener('keydown', onKey); clearInterval(rssTimer);
    navigator.mediaDevices?.removeEventListener?.('devicechange', onDeviceChange);
    document.querySelector('.shell')?.classList.remove('fusion-prod');
  } };
}

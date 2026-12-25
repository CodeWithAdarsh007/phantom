import { h, clear, toast, fmt, speakerColor, download } from '../services/dom';
import { fitCanvas } from '../components/canvas';
import { prefs } from '../services/state';
import type { Page } from './videolab';

interface Face { id: number; status: string; box: number[] | null; mouth: number[] | null; lips: number[][] | null; yaw: number | null }

export function liveStudio(): Page {
  const root = h('div', { class: 'page' });
  let ws: WebSocket | null = null;
  let stream: MediaStream | null = null;
  let ctx: AudioContext | null = null;
  let worklet: AudioWorkletNode | null = null;
  let running = false;
  let captureStartCtx = 0;
  let captureStarted = false;
  const diag = { pcmMessages: 0, audioSent: 0, framesSent: 0, ctxState: '', sink: '', ctxTime: 0 };
  (window as unknown as { __phantomLiveDiag: typeof diag }).__phantomLiveDiag = diag; // QA counters, local only
  let raf = 0;
  let frameTimer = 0;
  let faces: Face[] = [];
  let frameSize: [number, number] = [640, 360];
  let targets: number[] = [];
  const gains = new Map<string, GainNode>();
  const chanState = new Map<string, { gain: number; mute: boolean; solo: boolean }>();
  let master: GainNode | null = null;
  let recDest: MediaStreamAudioDestinationNode | null = null;
  let recorder: MediaRecorder | null = null;
  let recChunks: Blob[] = [];
  let bypass = false;
  let nextPlay = 0, lastEndSample = -1;
  const e2e: number[] = [];
  let underruns = 0, chunksIn = 0;
  let identity: Record<string, string> = {};
  let status: Record<string, any> = {};
  let hits: { id: number; x: number; y: number; w: number; h: number }[] = [];

  const video = h('video', { playsinline: true, muted: true, autoplay: true }) as HTMLVideoElement;
  const overlay = h('canvas') as HTMLCanvasElement;
  const badge = h('div', { class: 'live-badge' }, 'CAMERA OFF');
  const grab = document.createElement('canvas');
  const camSel = h('select', { class: 'input', 'aria-label': 'Camera' }) as HTMLSelectElement;
  const micSel = h('select', { class: 'input', 'aria-label': 'Microphone' }) as HTMLSelectElement;
  const outSel = h('select', { class: 'input', 'aria-label': 'Output device' }) as HTMLSelectElement;
  const modeSeg = h('div', { class: 'seg' });
  const ctxSeg = h('div', { class: 'seg' });
  const startBtn = h('button', { class: 'btn primary big', onclick: () => (running ? stop() : void start()) }, 'START LIVE');
  const abBtn = h('button', { class: 'btn', onclick: () => { bypass = !bypass; applyGains(); renderMixer(); } }, 'ORIGINAL');
  const recBtn = h('button', { class: 'btn', onclick: () => toggleRec() }, '● REC OUTPUT');
  const chans = h('div', { class: 'chans' });
  const metricsEl = h('div', { class: 'metrics' });
  const warnEl = h('div', { class: 'stack' });

  root.append(
    h('div', { class: 'page-title' }, h('h1', null, 'Live Studio'),
      h('span', { class: 'sub' }, 'camera + microphone → local Falcon per selected face → your headphones · near-real-time (buffered), not zero-latency')),
    h('div', { class: 'live-grid' },
      h('div', { class: 'panel dark' },
        h('div', { class: 'panel-head' }, h('h2', null, 'Camera'), h('span', { class: 'tag' }, 'click a face to extract it · click again to drop it')),
        h('div', { class: 'live-stage' }, video, overlay, badge),
        h('div', { class: 'live-ctl' }, startBtn, abBtn, recBtn, h('span', { class: 'mono lbl' }, 'MODE'), modeSeg, h('span', { class: 'mono lbl' }, 'CONTEXT'), ctxSeg),
        h('div', { class: 'live-ctl' },
          h('div', { class: 'field' }, h('label', null, 'Camera'), camSel),
          h('div', { class: 'field' }, h('label', null, 'Microphone'), micSel),
          h('div', { class: 'field' }, h('label', null, 'Output'), outSel))),
      h('div', { class: 'stack' },
        h('div', { class: 'panel dark mixer' }, h('div', { class: 'panel-head' }, h('h2', null, 'Live mixer'), h('span', { class: 'tag' }, 'gains are DSP only')), chans),
        warnEl)),
    h('div', { style: 'margin-top:24px' }, metricsEl),
    h('div', { class: 'notice', style: 'margin-top:16px' }, h('b', null, 'Use headphones'),
      h('span', null, 'Speakers feed the output back into the microphone. PHANTOM processes what the microphone captured; it does not cancel the sound people hear in the room.')),
  );

  const MODES = ['ECO', 'BALANCED', 'MAX'];
  let mode = prefs.mode();
  const CONTEXTS: [number, string, string][] = [
    [2, '2 s FAST', 'Falcon Studio setting: lowest compute, lower separation quality'],
    [3, '3 s', 'more context: ~225 ms per face per hop on MPS'],
    [4, '4 s QUALITY', 'best live quality, ~300 ms per face per hop: about one face per hop on an M-series Air']];
  let context = Number(localStorage.getItem('phantom.live.context') || '2');
  function renderContexts() {
    clear(ctxSeg);
    CONTEXTS.forEach(([c, label, tip]) => ctxSeg.append(h('button', { class: c === context ? 'on' : '', title: tip, onclick: () => {
      context = c; localStorage.setItem('phantom.live.context', String(c)); renderContexts();
      ws?.readyState === 1 && ws.send(JSON.stringify({ type: 'context', seconds: c }));
    } }, label)));
  }
  renderContexts();
  function renderModes() {
    clear(modeSeg);
    MODES.forEach((m) => modeSeg.append(h('button', { class: m === mode ? 'on' : '', title: `${MODES.indexOf(m) + 1} speaker(s) per 0.5 s hop`, onclick: () => {
      mode = m; prefs.setMode(m); renderModes();
      ws?.readyState === 1 && ws.send(JSON.stringify({ type: 'mode', mode: m }));
    } }, m)));
  }
  renderModes();

  async function listDevices() {
    const devs = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    const fill = (sel: HTMLSelectElement, kind: string, label: string) => {
      const cur = sel.value;
      clear(sel);
      devs.filter((d) => d.kind === kind).forEach((d, i) => sel.append(h('option', { value: d.deviceId }, d.label || `${label} ${i + 1}`)));
      if (cur) sel.value = cur;
    };
    fill(camSel, 'videoinput', 'Camera'); fill(micSel, 'audioinput', 'Microphone'); fill(outSel, 'audiooutput', 'Output');
    if (!outSel.options.length) outSel.append(h('option', { value: '' }, 'System default'));
  }
  void listDevices();
  navigator.mediaDevices?.addEventListener?.('devicechange', onDeviceChange);
  function onDeviceChange() {
    void listDevices();
    if (running && stream && stream.getTracks().some((t) => t.readyState === 'ended')) {
      warn('A capture device disconnected. Live processing stopped; choose a device and press START again.');
      stop();
    }
  }
  outSel.onchange = async () => { const c = ctx as AudioContext & { setSinkId?: (id: string) => Promise<void> }; if (c?.setSinkId) await c.setSinkId(outSel.value).catch((e: Error) => toast(e.message, 'err')); };

  function warn(msg: string, kind: 'warn' | 'err' = 'warn') {
    warnEl.prepend(h('div', { class: `notice ${kind}` }, h('b', null, kind === 'err' ? 'Error' : 'Warning'), h('span', null, msg)));
    while (warnEl.childElementCount > 4) warnEl.lastElementChild?.remove();
  }

  async function start() {
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { deviceId: camSel.value ? { exact: camSel.value } : undefined, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
        audio: { deviceId: micSel.value ? { exact: micSel.value } : undefined, echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
      });
    } catch (e) {
      warn(`Camera/microphone permission was refused or the device is busy (${(e as Error).name}). Allow access in the browser and System Settings → Privacy.`, 'err');
      return;
    }
    await listDevices();
    video.srcObject = stream;
    ctx = new AudioContext({ sampleRate: 16000, latencyHint: 'interactive' });
    const c = ctx as AudioContext & { setSinkId?: (id: string) => Promise<void> };
    diag.sink = outSel.value;
    // 'default' is already where a new context plays; calling setSinkId('default') stalled the audio clock in Chrome QA.
    if (outSel.value && outSel.value !== 'default' && c.setSinkId) await c.setSinkId(outSel.value).catch(() => undefined);
    await ctx.audioWorklet.addModule('/capture-worklet.js');
    const src = ctx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
    worklet = new AudioWorkletNode(ctx, 'phantom-capture');
    const sink = ctx.createGain(); sink.gain.value = 0;
    src.connect(worklet); worklet.connect(sink); sink.connect(ctx.destination);
    master = ctx.createGain();
    const lim = ctx.createDynamicsCompressor();
    lim.threshold.value = -1; lim.knee.value = 0; lim.ratio.value = 20; lim.attack.value = 0.002; lim.release.value = 0.15;
    recDest = ctx.createMediaStreamDestination();
    master.connect(lim); lim.connect(ctx.destination); lim.connect(recDest);
    gains.clear(); e2e.length = 0; underruns = 0; chunksIn = 0; lastEndSample = -1; nextPlay = 0; faces = []; targets = []; identity = {};
    ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/live`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => ws!.send(JSON.stringify({ type: 'start', mode, device: prefs.device(), context }));
    ws.onmessage = (ev) => onMessage(ev.data);
    ws.onclose = (ev) => {
      if (ev.code === 1013) warn('Fusion Studio is using the live engine in another tab. Stop it there, then press START again.', 'err');
      if (running) { if (ev.code !== 1013) warn('Connection to the PHANTOM server closed. Live processing stopped.', 'err'); stop(); }
    };
    worklet.port.onmessage = (ev) => {
      const d = ev.data;
      if (d.type === 'start') { captureStartCtx = d.startFrame / d.sampleRate; captureStarted = true; }
      else if (d.type === 'pcm') diag.pcmMessages++;
      if (d.type === 'pcm' && ws?.readyState === 1 && running) {
        diag.audioSent++;
        const buf = new ArrayBuffer(16 + d.pcm.byteLength);
        const dv = new DataView(buf);
        dv.setUint8(0, 1); dv.setFloat64(8, d.start, true);
        new Float32Array(buf, 16).set(d.pcm);
        ws.send(buf);
      }
    };
    running = true;
    // Watchdog: if the audio clock does not advance, nothing is captured or played. Say so instead of sitting silent.
    const t0 = ctx.currentTime;
    window.setTimeout(() => {
      if (running && ctx && ctx.currentTime - t0 < 0.5) warn(`The audio output device is not running (audio clock stuck at ${ctx.currentTime.toFixed(2)} s), so the microphone is not being read. Choose another output device or reload the page.`, 'err');
    }, 1500);
    startBtn.textContent = 'STOP';
    startBtn.classList.replace('primary', 'danger');
    badge.textContent = 'STARTING…'; badge.classList.add('on');
    startFrames();
    raf = requestAnimationFrame(draw);
    renderMixer();
  }

  function stop() {
    running = false;
    captureStarted = false;
    if (ws?.readyState === 1) ws.send(JSON.stringify({ type: 'stop' }));
    ws?.close(); ws = null;
    stream?.getTracks().forEach((t) => t.stop()); stream = null;
    video.srcObject = null;
    if (recorder?.state === 'recording') toggleRec();
    void ctx?.close(); ctx = null; worklet = null;
    clearTimeout(frameTimer);
    cancelAnimationFrame(raf);
    startBtn.textContent = 'START LIVE';
    startBtn.classList.replace('danger', 'primary');
    badge.textContent = 'CAMERA OFF'; badge.classList.remove('on');
    fitCanvas(overlay).clearRect(0, 0, overlay.width, overlay.height);
  }

  function audioClockMs(perfMs: number): number {
    if (!ctx) return 0;
    const ts = ctx.getOutputTimestamp();
    const ctxTime = (ts.contextTime ?? ctx.currentTime) + (perfMs - (ts.performanceTime ?? performance.now())) / 1000;
    return (ctxTime - captureStartCtx) * 1000;
  }

  let warnedArrivalStamp = false;
  function arrivalStamped() {
    // Measured (synthetic S02): video 40 ms early costs ~0 dB, video 40 ms LATE drops separation from +11.8 to ~+0.4 dB.
    if (warnedArrivalStamp) return;
    warnedArrivalStamp = true;
    warn('This browser does not report camera capture timestamps, so frames are stamped when they arrive, i.e. slightly late. Falcon is very sensitive to late video (one frame late can erase the separation). Chrome reports capture times; prefer it for Live Studio.');
  }
  function startFrames() {
    let last = 0;
    const v = video as HTMLVideoElement & { requestVideoFrameCallback?: (cb: (now: number, meta: { captureTime?: number; expectedDisplayTime: number }) => void) => number };
    const send = (perf: number) => {
      if (!running || !ws || ws.readyState !== 1 || !video.videoWidth || !captureStarted) return;
      if (perf - last < 38) return; // ≤ 25 fps
      last = perf;
      const w = 640, hh = Math.round((video.videoHeight / video.videoWidth) * w);
      grab.width = w; grab.height = hh;
      grab.getContext('2d')!.drawImage(video, 0, 0, w, hh);
      frameSize = [w, hh];
      const t = audioClockMs(perf);
      grab.toBlob(async (b) => {
        if (!b || !ws || ws.readyState !== 1) return;
        const jpg = new Uint8Array(await b.arrayBuffer());
        const buf = new ArrayBuffer(16 + jpg.byteLength);
        const dv = new DataView(buf);
        dv.setUint8(0, 2); dv.setFloat64(8, t, true);
        new Uint8Array(buf, 16).set(jpg);
        if (ws.bufferedAmount < 2_000_000) { ws.send(buf); diag.framesSent++; } // never queue unbounded frames
      }, 'image/jpeg', 0.75);
    };
    if (v.requestVideoFrameCallback) {
      const loop = (_now: number, meta: { captureTime?: number; expectedDisplayTime: number }) => { if (meta.captureTime == null) arrivalStamped(); send(meta.captureTime ?? performance.now()); if (running) v.requestVideoFrameCallback!(loop); };
      v.requestVideoFrameCallback(loop);
    } else {
      const tick = () => { arrivalStamped(); send(performance.now()); if (running) frameTimer = window.setTimeout(tick, 20); };
      tick();
    }
  }

  function onMessage(data: string | ArrayBuffer) {
    if (typeof data === 'string') {
      const m = JSON.parse(data);
      if (m.type === 'tracks') { faces = m.faces; frameSize = m.frame; }
      else if (m.type === 'status') { status = m; renderMetrics(); }
      else if (m.type === 'identity') { identity = Object.fromEntries(m.states.map((s: any) => [String(s.speaker), s.state])); renderMixer(); }
      else if (m.type === 'warning') warn(m.message);
      else if (m.type === 'error') warn(m.message, 'err');
      else if (m.type === 'started') { badge.textContent = `LIVE · ${m.device.toUpperCase()} · BUFFERED`; toast(`Live engine running on ${m.device.toUpperCase()}. Click a face.`, 'ok'); }
      return;
    }
    if (!ctx) return;
    const dv = new DataView(data);
    const hl = dv.getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, hl)));
    const n: number = header.n;
    const streams: string[] = header.streams;
    const pcmOff = 4 + hl;
    chunksIn++;
    const contiguous = header.start === lastEndSample;
    const now = ctx.currentTime;
    let T = contiguous ? nextPlay : now + 0.12;
    if (contiguous && T < now + 0.01) { underruns++; T = now + 0.12; }
    lastEndSample = header.start + n;
    nextPlay = T + n / 16000;
    streams.forEach((key, i) => {
      const i16 = new Int16Array(data.slice(pcmOff + i * n * 2, pcmOff + (i + 1) * n * 2));
      const buf = ctx!.createBuffer(1, n, 16000);
      const ch = buf.getChannelData(0);
      for (let k = 0; k < n; k++) ch[k] = i16[k] / 32767;
      const g = ensureGain(key);
      const s = ctx!.createBufferSource();
      s.buffer = buf; s.connect(g); s.start(T);
    });
    const captureCtx = captureStartCtx + header.start / 16000;
    const lat = (T - captureCtx) + ((ctx as any).outputLatency || ctx.baseLatency || 0);
    e2e.push(lat * 1000); if (e2e.length > 40) e2e.shift();
  }

  function ensureGain(key: string): GainNode {
    let g = gains.get(key);
    if (!g && ctx && master) {
      g = ctx.createGain(); g.connect(master); gains.set(key, g);
      if (!chanState.has(key)) chanState.set(key, { gain: 1, mute: false, solo: false });
      applyGains(); renderMixer();
    }
    return g!;
  }

  function applyGains() {
    if (!ctx) return;
    const tk = [...gains.keys()].filter((k) => k !== 'mix');
    const anySolo = tk.some((k) => chanState.get(k)?.solo && !chanState.get(k)?.mute);
    for (const [k, g] of gains) {
      let v: number;
      if (k === 'mix') v = bypass ? 1 : 0;
      else { const s = chanState.get(k)!; v = bypass ? 0 : (!s.mute && (s.solo || !anySolo) && targets.includes(Number(k)) ? s.gain : 0); }
      g.gain.setTargetAtTime(v, ctx.currentTime, 0.012);
    }
  }

  function renderMixer() {
    clear(chans);
    abBtn.classList.toggle('on', bypass);
    if (!targets.length) {
      chans.append(h('div', { class: 'panel-body mono', style: 'color:#a9aba4' }, running ? 'Click a face in the camera view to start extracting that person. Order of clicks = priority when the mode limits how many run.' : 'Press START LIVE, allow camera and microphone, then click a face.'));
    }
    targets.forEach((t, i) => {
      const key = String(t);
      const st = chanState.get(key) || { gain: 1, mute: false, solo: false };
      chanState.set(key, st);
      const color = speakerColor(i + 1);
      const running_ = i < (MODES.indexOf(mode) + 1) - (status.degraded ? 1 : 0);
      const fader = h('input', { type: 'range', class: 'fader', min: '0', max: '200', value: String(Math.round(st.gain * 100)) }) as HTMLInputElement;
      const pct = h('span', { class: 'ch-pct mono' }, `${Math.round(st.gain * 100)}%`);
      fader.oninput = () => { st.gain = parseInt(fader.value) / 100; pct.textContent = `${fader.value}%`; applyGains(); };
      const idState = identity[key] || (running_ ? 'TRACKING' : 'QUEUED');
      chans.append(h('div', { class: `chan ${st.mute ? 'muted' : ''} ${!running_ ? 'silent' : ''}`, style: `--c:${color}` },
        h('div', { class: 'ch-num' }, String(i + 1).padStart(2, '0')),
        h('div', { class: 'ch-body' },
          h('div', { class: 'ch-top' }, h('span', { class: 'ch-name static' }, `Face #${t}`), h('span', { class: `badge state-${idState}` }, running_ ? idState : 'NOT RUN (mode limit)'),
            h('span', { class: 'mono lbl' }, status.visible ? '' : '')),
          h('div', { class: 'ch-ctl' }, fader, pct,
            h('button', { class: `btn small ${st.mute ? 'on-red' : ''}`, onclick: () => { st.mute = !st.mute; applyGains(); renderMixer(); } }, 'M'),
            h('button', { class: `btn small ${st.solo ? 'on' : ''}`, onclick: () => { st.solo = !st.solo; applyGains(); renderMixer(); } }, 'S'),
            h('button', { class: 'btn small', title: 'raise priority', onclick: () => { targets.splice(i, 1); targets.unshift(t); sendSelect(); } }, '▲'),
            h('button', { class: 'btn small', title: 'stop extracting this face', onclick: () => { targets.splice(i, 1); sendSelect(); } }, '✕')))));
    });
    chans.append(h('div', { class: 'chan orig' }, h('div', { class: 'ch-num' }, 'MIX'), h('div', { class: 'ch-body' },
      h('div', { class: 'ch-top' }, h('span', { class: 'ch-name static' }, 'Original microphone (same delay)'), h('span', { class: `badge ${bypass ? 'red' : 'black'}` }, bypass ? 'LISTENING' : 'A/B')))));
  }

  function sendSelect() {
    ws?.readyState === 1 && ws.send(JSON.stringify({ type: 'select', targets }));
    applyGains(); renderMixer();
  }

  overlay.addEventListener('click', (e) => {
    const r = overlay.getBoundingClientRect();
    const x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = hits.find((b) => x >= b.x && x <= b.x + b.w && y >= b.y - 24 && y <= b.y + b.h);
    if (!hit) return;
    const i = targets.indexOf(hit.id);
    if (i >= 0) targets.splice(i, 1); else targets.push(hit.id);
    sendSelect();
  });

  function draw() {
    const c = fitCanvas(overlay);
    const cw = overlay.clientWidth, ch = overlay.clientHeight;
    c.clearRect(0, 0, cw, ch);
    hits = [];
    if (video.videoWidth) {
      const s = Math.min(cw / video.videoWidth, ch / video.videoHeight);
      const ox = (cw - video.videoWidth * s) / 2, oy = (ch - video.videoHeight * s) / 2;
      const k = (video.videoWidth / frameSize[0]) * s;
      for (const f of faces) {
        if (!f.box) continue;
        const ti = targets.indexOf(f.id);
        const color = ti >= 0 ? speakerColor(ti + 1) : '#EAECE7';
        const [x0, y0, x1, y1] = f.box;
        const x = ox + x0 * k, y = oy + y0 * k, w = (x1 - x0) * k, hh = (y1 - y0) * k;
        c.lineWidth = 4; c.strokeStyle = '#181818'; c.strokeRect(x - 3, y - 3, w + 6, hh + 6);
        c.strokeStyle = color; if (ti < 0) c.setLineDash([8, 6]); c.strokeRect(x, y, w, hh); c.setLineDash([]);
        if (f.lips) { c.beginPath(); f.lips.forEach(([lx, ly], i) => (i ? c.lineTo(ox + lx * k, oy + ly * k) : c.moveTo(ox + lx * k, oy + ly * k))); c.closePath(); c.lineWidth = 2; c.strokeStyle = color; c.stroke(); }
        const label = ti >= 0 ? `#${f.id} · CH ${String(ti + 1).padStart(2, '0')} · ${identity[String(f.id)] || f.status}` : `#${f.id} · CLICK TO EXTRACT`;
        c.font = '800 13px Poppins, sans-serif';
        const tw = c.measureText(label).width + 12;
        c.fillStyle = '#181818'; c.fillRect(x - 3, y - 25, tw + 4, 22);
        c.fillStyle = color; c.fillRect(x - 1, y - 23, tw, 18);
        c.fillStyle = '#181818'; c.fillText(label, x + 5, y - 9);
        hits.push({ id: f.id, x, y, w, h: hh });
      }
    }
    raf = requestAnimationFrame(draw);
  }

  function toggleRec() {
    if (!recDest) { toast('Start live first.'); return; }
    if (recorder?.state === 'recording') {
      recorder.stop(); recBtn.textContent = '● REC OUTPUT'; recBtn.classList.remove('on');
      return;
    }
    recChunks = [];
    recorder = new MediaRecorder(recDest.stream);
    recorder.ondataavailable = (e) => recChunks.push(e.data);
    recorder.onstop = () => download(URL.createObjectURL(new Blob(recChunks, { type: recorder!.mimeType })), `phantom-live-${Date.now()}.webm`);
    recorder.start(1000);
    recBtn.textContent = '■ STOP REC'; recBtn.classList.add('on');
  }

  function renderMetrics() {
    diag.ctxState = ctx?.state || ''; diag.ctxTime = ctx?.currentTime || 0;
    clear(metricsEl);
    const med = (a: number[]) => (a.length ? [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)] : null);
    const hop = 500;
    const comp = status.hop_compute_ms_median;
    metricsEl.append(
      mt('Status', running ? 'LIVE · BUFFERED' : 'STOPPED', 'near-real-time windowed extraction', running ? 'lime' : ''),
      mt('Device · mode', `${String(status.device || '—').toUpperCase()} · ${status.mode || mode}`, `${status.budget ?? '—'} speaker(s) per hop${status.degraded ? ' · DEGRADED' : ''}`, status.degraded ? 'violet' : ''),
      mt('Falcon window', status.infer_ms_median != null ? `${fmt.ms(status.infer_ms_median)} ms` : '—', `p95 ${fmt.ms(status.infer_ms_p95)} ms per ${status.context_s ?? context} s window`, ''),
      mt('Compute per hop', comp != null ? `${fmt.ms(comp)} ms` : '—', `budget ${hop} ms · load ${comp != null ? Math.round((comp / hop) * 100) : '—'}%`, comp != null && comp > 0.9 * hop ? 'violet' : ''),
      mt('End-to-end latency', e2e.length ? `${fmt.ms(med(e2e))} ms` : '—', 'capture clock → speaker, measured per chunk (excl. mic input latency)', 'blue'),
      mt('Vision', status.vision_ms_median != null ? `${fmt.ms(status.vision_ms_median)} ms` : '—', `camera ${status.camera_fps ?? '—'} fps · jitter σ ${status.frame_interval_ms_std ?? '—'} ms`, ''),
      mt('Dropped / skipped', `${status.video_dropped ?? 0} fr · ${status.skipped_windows ?? 0} win`, `audio gaps ${status.audio_gaps ?? 0} · underruns ${underruns}`, (status.skipped_windows || underruns) ? 'violet' : ''),
      mt('Windows run', String(status.windows ?? 0), `${chunksIn} chunks played · ${status.audio_seconds ?? 0} s audio`, ''),
    );
  }
  function mt(k: string, v: string, n: string, cls: string) {
    return h('div', { class: `metric ${cls}` }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v), h('div', { class: 'n' }, n));
  }
  renderMixer(); renderMetrics();
  return { el: root, dispose() { stop(); navigator.mediaDevices?.removeEventListener?.('devicechange', onDeviceChange); } };
}

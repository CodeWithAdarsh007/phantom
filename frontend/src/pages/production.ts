// Production / recording mode: fullscreen, chrome-free layouts for screen capture (16:9 or 9:16).
// Every number drawn here comes from the session, the registry or saved benchmark files. Nothing is
// simulated; layouts that lack data say so on screen instead of inventing it.
import { h, clear, toast, fmt, speakerColor, download } from '../services/dom';
import { api, waitJob, type Session, type Tracks, type Identity } from '../services/api';
import { drawOverlay, drawWaveform, fitCanvas } from '../components/canvas';
import { RealityMixer } from '../audio/mixer';
import { getCurrentSession } from '../services/state';
import type { Page } from './videolab';

const LAYOUTS = ['clean', 'overlay', 'lips', 'mixer', 'waves', 'sizes', 'score'] as const;
type Layout = typeof LAYOUTS[number];
const LAYOUT_LABEL: Record<Layout, string> = {
  clean: 'Clean video', overlay: 'Tracking overlay', lips: 'Lip crops (Falcon input)', mixer: 'Reality mixer',
  waves: 'Waveform: original vs separated', sizes: 'Model sizes', score: 'Scorecard',
};

export function productionMode(params: URLSearchParams): Page {
  const shell = document.querySelector('.shell');
  shell?.classList.add('prod-mode');
  const root = h('div', { class: 'prod-root' });
  let layout: Layout = (LAYOUTS as readonly string[]).includes(params.get('layout') || '') ? params.get('layout') as Layout : 'overlay';
  let portrait = params.get('aspect') !== '16x9';
  let guides = false;
  let fitMode: 'contain' | 'cover' = params.get('fit') === 'cover' ? 'cover' : 'contain';
  let disposed = false;
  let mixer: RealityMixer | null = null;
  let session: Session | null = null;
  let tracks: Tracks | null = null;
  let waves: { peaks: Record<string, number[]> } | null = null;
  let identity: Identity | null = null;
  let registry: Record<string, any> | null = null;
  let bench: Record<string, any> | null = null;
  let raf = 0;
  let cropTimer = 0;

  const sel = h('select', { class: 'input', 'aria-label': 'Session' }) as HTMLSelectElement;
  const layoutSel = h('select', { class: 'input', 'aria-label': 'Layout' }, ...LAYOUTS.map((l, i) => h('option', { value: l }, `${i + 1}. ${LAYOUT_LABEL[l]}`))) as HTMLSelectElement;
  const playBtn = h('button', { class: 'btn small', onclick: () => togglePlay() }, '▶ PLAY');
  const aspectBtn = h('button', { class: 'btn small', onclick: () => { portrait = !portrait; render(); } }, '');
  const guideBtn = h('button', { class: 'btn small', onclick: () => { guides = !guides; render(); } }, 'SAFE ZONES');
  const origBtn = h('button', { class: 'btn small', onclick: () => { if (mixer) { mixer.setBypass(!mixer.bypass); render(); } } }, 'ORIGINAL');
  const expBtn = h('button', { class: 'btn small', onclick: () => void exportAssets() }, 'EXPORT ASSETS');
  const embChk = h('input', { type: 'checkbox', title: 'Voiceprints are biometric data: include only with consent' }) as HTMLInputElement;
  const embLbl = h('label', { style: 'display:flex;gap:4px;align-items:center' }, embChk, 'incl. voiceprints');
  const mp4Btn = h('button', { class: 'btn small', onclick: () => void exportMix() }, 'EXPORT MIX MP4');
  const bar = h('div', { class: 'prod-bar' },
    h('a', { class: 'btn small', href: '#/lab' }, '← EXIT'), sel, layoutSel, playBtn, origBtn, aspectBtn, guideBtn, expBtn, embLbl, mp4Btn,
    h('span', { style: 'margin-left:auto' }, 'SPACE play · ←/→ seek · 1–6 solo · 0 restore · O original · L layout · P aspect · G safe zones · C crop/fit · H hide bar'));
  const stage = h('div', { class: 'prod-canvas' });
  root.append(bar, stage);
  layoutSel.value = layout;
  layoutSel.onchange = () => { layout = layoutSel.value as Layout; render(); };
  sel.onchange = () => void load(sel.value);

  const video = h('video', { class: 'p-video', playsinline: true, muted: true, preload: 'auto' }) as HTMLVideoElement;
  const ovl = h('canvas', { class: 'p-ovl' }) as HTMLCanvasElement;

  async function init() {
    try {
      const [list, reg, b] = await Promise.all([api.sessions(), api.registry().catch(() => null), api.benchmarks().catch(() => null)]);
      registry = reg; bench = b;
      const ready = list.sessions.filter((s) => s.status === 'ready');
      clear(sel);
      ready.forEach((s) => sel.append(h('option', { value: s.id }, `${s.name} · ${s.n_speakers} spk · ${s.classification}`)));
      const want = params.get('session') || getCurrentSession();
      const id = ready.find((s) => s.id === want)?.id || ready[0]?.id;
      if (!id) { render(); return; }
      sel.value = id;
      await load(id);
    } catch (e) { toast(`Production mode could not load: ${(e as Error).message}`, 'err'); }
  }

  async function load(id: string) {
    mixer?.dispose(); mixer = null;
    session = await api.session(id);
    if (disposed) return;
    [tracks, waves, identity] = await Promise.all([
      api.json<Tracks>(id, 'tracks').catch(() => null), api.json<{ peaks: Record<string, number[]> }>(id, 'waveforms').catch(() => null),
      api.json<Identity>(id, 'identity').catch(() => null)]);
    const m = new RealityMixer();
    m.setOriginal(await m.decode(api.file(id, 'audio/original_mix.wav')), null);
    for (const sp of session.speakers || []) {
      m.addChannel(String(sp.index), await m.decode(api.file(id, `audio/speaker_${String(sp.index).padStart(2, '0')}.wav`)), null);
    }
    if (disposed) { m.dispose(); return; }
    mixer = m;
    video.src = api.file(id, 'preview.mp4');
    mixer.attachVideo(video);
    mixer.onEnded = () => render();
    render();
  }

  function togglePlay() {
    if (!mixer) return;
    if (mixer.isPlaying()) mixer.pause(); else void mixer.play();
    playBtn.textContent = mixer.isPlaying() ? '❚❚ PAUSE' : '▶ PLAY';
  }

  function names(): Record<string, string> { return Object.fromEntries((session?.speakers || []).map((s) => [String(s.index), s.name])); }
  function colors(): Record<string, string> { return Object.fromEntries((session?.speakers || []).map((s) => [String(s.index), speakerColor(s.index)])); }

  function render() {
    cancelAnimationFrame(raf); clearInterval(cropTimer);
    aspectBtn.textContent = portrait ? '9:16' : '16:9';
    guideBtn.classList.toggle('on', guides);
    origBtn.classList.toggle('on', !!mixer?.bypass);
    playBtn.textContent = mixer?.isPlaying() ? '❚❚ PAUSE' : '▶ PLAY';
    clear(stage);
    const frame = h('div', { class: `frame ${portrait ? 'portrait' : 'landscape'}` });
    stage.append(frame);
    if (!session) {
      frame.append(h('div', { class: 'p-title', style: 'left:6%;top:40%;font-size:6vh;color:#EAECE7' }, 'No processed session yet.'),
        h('div', { class: 'p-chip', style: 'left:6%;top:52%' }, 'Process a video in Video Lab first'));
      return;
    }
    const fs = (f: number) => `calc(${f} * var(--u))`;
    frame.style.setProperty('--u', portrait ? '1vh' : '0.56vw');
    const classChip = h('div', { class: 'p-chip', style: `right:4%;top:${portrait ? 15 : 4}%;font-size:${fs(1.5)};background:${session.classification === 'synthetic' ? '#C3AEFF' : '#76B8FF'}` },
      session.classification === 'synthetic' ? 'SYNTHETIC TEST CLIP' : session.classification.toUpperCase());
    const procChip = h('div', { class: 'p-chip', style: `left:4%;top:${portrait ? 15 : 4}%;font-size:${fs(1.5)};background:${mixer?.bypass ? '#FF6464' : '#D7FF38'}` },
      mixer?.bypass ? 'ORIGINAL AUDIO' : 'PHANTOM · PROCESSED');

    if (layout === 'clean' || layout === 'overlay' || layout === 'mixer' || layout === 'lips') {
      const vidBox = h('div', { style: layout === 'clean' || layout === 'overlay' ? 'position:absolute;inset:0' : `position:absolute;left:0;right:0;top:0;height:${portrait ? 52 : 62}%` });
      video.classList.toggle('contain', fitMode === 'contain');
      vidBox.append(video, ovl);
      frame.append(vidBox);
      if (layout !== 'clean') frame.append(procChip, classChip);
      if (layout === 'mixer') frame.append(mixerPanel(fs, portrait));
      if (layout === 'lips') frame.append(lipsPanel(fs));
      const loop = () => {
        if (layout !== 'clean' && mixer) {
          const muted = new Set<string>(), soloed = new Set<string>();
          for (const k of mixer.keys()) { const s = mixer.state(k); if (s.mute) muted.add(k); if (s.solo) soloed.add(k); }
          drawOverlay(ovl, video, tracks, { t: mixer.position(), names: names(), colors: colors(), muted, soloed, showLips: layout === 'lips', showMouthBox: layout === 'lips', big: !portrait || fitMode === 'cover', fit: fitMode });
          if (layout === 'mixer') updateMixerBars();
        }
        raf = requestAnimationFrame(loop);
      };
      loop();
    } else if (layout === 'waves') {
      frame.append(wavesPanel(fs));
    } else if (layout === 'sizes') {
      frame.append(sizesPanel(fs));
    } else {
      frame.append(scorePanel(fs));
    }
    if (guides && portrait) {
      // Instagram Reels UI: top bar ~14%, caption/controls ~20% bottom, action rail ~14% right.
      frame.append(h('div', { class: 'safe-guide', style: 'left:0;right:0;top:0;height:14%' }),
        h('div', { class: 'safe-guide', style: 'left:0;right:0;bottom:0;height:20%' }),
        h('div', { class: 'safe-guide', style: 'right:0;top:14%;bottom:20%;width:14%' }));
    }
  }

  let bars: { key: string; fill: HTMLElement; pc: HTMLElement; row: HTMLElement }[] = [];
  function mixerPanel(fs: (f: number) => string, por: boolean) {
    bars = [];
    const p = h('div', { class: 'p-mixer', style: `top:${por ? 52 : 62}%;bottom:${por ? 20 : 0}%;font-size:${fs(por ? 3.2 : 2.6)};align-content:start` });
    for (const sp of session!.speakers || []) {
      const key = String(sp.index);
      const fill = h('i'), pc = h('span', { class: 'pc' }, '');
      const row = h('div', { class: 'p-ch', style: `--c:${speakerColor(sp.index)}` }, h('span', { class: 'n' }, String(sp.index)), h('div', { class: 'bar' }, fill), pc);
      bars.push({ key, fill, pc, row });
      p.append(row);
    }
    return p;
  }
  function updateMixerBars() {
    if (!mixer) return;
    for (const b of bars) {
      const g = mixer.bypass ? 0 : mixer.effectiveGain(b.key);
      const lvl = mixer.level(b.key);
      b.fill.style.width = `${Math.min(100, (g / 2) * 100)}%`;
      b.fill.style.opacity = String(0.55 + 0.45 * Math.min(1, lvl * 4));
      b.pc.textContent = g === 0 ? 'OFF' : `${Math.round(g * 100)}%`;
      b.row.classList.toggle('off', g === 0);
    }
  }

  function lipsPanel(fs: (f: number) => string) {
    const p = h('div', { style: `position:absolute;left:4%;right:4%;top:${portrait ? 54 : 64}%;bottom:${portrait ? 21 : 3}%;display:grid;gap:2%;align-content:start` });
    const imgs: { sp: number; img: HTMLImageElement }[] = [];
    for (const sp of session!.speakers || []) {
      const img = h('img', { class: 'crop-strip', alt: `mouth crops speaker ${sp.index}`, style: `height:${fs(portrait ? 6.5 : 7)};width:auto;max-width:100%;border:0` }) as HTMLImageElement;
      imgs.push({ sp: sp.index, img });
      p.append(h('div', { style: `border:4px solid ${speakerColor(sp.index)};background:#181818` },
        h('div', { style: `font-family:var(--font-mono);font-weight:700;font-size:${fs(1.4)};padding:2px 6px;color:${speakerColor(sp.index)}` }, `${sp.name.toUpperCase()} · FALCON INPUT · 2 s`), img));
    }
    p.append(h('div', { style: `font-family:var(--font-mono);font-size:${fs(1.2)};color:#a9aba4` }, '96×96 grayscale per frame at 25 fps; Falcon centre-crops 88×88. Real model input from this session.'));
    const upd = () => {
      if (!mixer || !session) return;
      const slot = Math.floor(mixer.position() * 25);
      for (const { sp, img } of imgs) img.src = `/api/sessions/${session.id}/crop/${sp}/${slot}`;
    };
    upd();
    cropTimer = window.setInterval(upd, 280);
    return p;
  }

  function wavesPanel(fs: (f: number) => string) {
    const p = h('div', { style: `position:absolute;left:4%;right:4%;top:${portrait ? 15 : 6}%;bottom:${portrait ? 21 : 5}%;display:flex;flex-direction:column;gap:2%` });
    p.append(h('div', { class: 'p-title', style: `position:static;font-size:${fs(portrait ? 4.4 : 4)};color:#EAECE7` }, 'One mixture in.', h('br'), h('span', { style: 'color:#D7FF38' }, 'One track per face out.')));
    const rows: { c: HTMLCanvasElement; key: string; color: string }[] = [];
    const add = (key: string, label: string, color: string) => {
      const c = h('canvas', { style: 'width:100%;flex:1;min-height:0;display:block;border:4px solid #181818' }) as HTMLCanvasElement;
      p.append(h('div', { style: `font-family:var(--font-mono);font-weight:700;font-size:${fs(1.5)};color:${color}` }, label), c);
      rows.push({ c, key, color });
    };
    add('original', 'ORIGINAL MIXTURE (microphone)', '#EAECE7');
    for (const sp of session!.speakers || []) add(String(sp.index), `${sp.name.toUpperCase()} · FALCON OUTPUT`, speakerColor(sp.index));
    p.append(h('div', { style: `font-family:var(--font-mono);font-size:${fs(1.2)};color:#a9aba4` }, `Peak envelopes of the real files in this session · ${session!.classification} media`));
    const loop = () => {
      const prog = mixer && mixer.duration ? mixer.position() / mixer.duration : -1;
      for (const r of rows) drawWaveform(r.c, waves?.peaks[r.key] || [], r.color, { progress: prog, bg: '#232323' });
      raf = requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
    return p;
  }

  function sizesPanel(fs: (f: number) => string) {
    const p = h('div', { class: 'p-sizes', style: `top:${portrait ? 14 : 0}%;bottom:${portrait ? 20 : 0}%` });
    p.append(h('div', { class: 'p-title', style: `position:static;font-size:${fs(portrait ? 5 : 4.2)};color:#D7FF38` }, 'The whole stack', h('br'), 'runs on this laptop.'));
    if (!registry) { p.append(h('div', { class: 'p-chip', style: 'position:static' }, 'Registry unavailable')); return p; }
    for (const m of registry.models.filter((x: any) => x.installed)) {
      const params = m.params_total ? ` · ${(m.params_total / 1e6).toFixed(2)} M params` : '';
      const note = m.id === 'deepfilternet3' ? ' (binary incl. runtime)' : '';
      p.append(h('div', { class: 'p-size-row', style: `font-size:${fs(portrait ? 2.3 : 2)}` },
        h('span', { class: 'nm' }, m.name, h('small', { style: `display:block;font-weight:400;font-family:var(--font-mono);font-size:${fs(1.2)};text-transform:none` }, `${m.required ? 'core' : 'optional'}${params}${note}`)),
        h('span', { class: 'sz' }, `${fmt.mb(m.size_bytes)} MB`)));
    }
    p.append(h('div', { class: 'p-size-row', style: `font-size:${fs(portrait ? 2.8 : 2.4)};border-bottom-color:#D7FF38` },
      h('span', { class: 'nm', style: 'color:#D7FF38' }, 'Core stack'), h('span', { class: 'sz' }, `${fmt.mb(registry.core_weight_bytes)} MB`)));
    p.append(h('div', { style: `font-family:var(--font-mono);font-size:${fs(1.2)};color:#a9aba4` }, 'File sizes measured on disk from model_registry.json (SHA-256 verified). Parameter counts from the loaded modules.'));
    return p;
  }

  function scorePanel(fs: (f: number) => string) {
    const s = session!;
    const p = h('div', { class: 'p-sizes', style: `top:${portrait ? 14 : 0}%;bottom:${portrait ? 20 : 0}%` });
    p.append(h('div', { class: 'p-title', style: `position:static;font-size:${fs(portrait ? 5 : 4.2)};color:#D7FF38` }, 'Scorecard'));
    const row = (k: string, v: string) => p.append(h('div', { class: 'p-size-row', style: `font-size:${fs(portrait ? 2.2 : 1.9)}` }, h('span', { class: 'nm' }, k), h('span', { class: 'sz' }, v)));
    const ex = s.extraction;
    row('Speakers separated', String(s.n_speakers));
    row('Clip length', `${s.duration.toFixed(1)} s`);
    if (ex) {
      row('Device', ex.device.toUpperCase());
      row('Falcon time / speaker', `${(ex.inference_ms_per_speaker.reduce((a, b) => a + b, 0) / ex.inference_ms_per_speaker.length / 1000).toFixed(1)} s`);
      row('Real-time factor', `${(ex.rtf_per_speaker.reduce((a, b) => a + b, 0) / ex.rtf_per_speaker.length).toFixed(2)}× (offline)`);
    }
    if (identity?.state_counts) row('Voice identity checks', Object.entries(identity.state_counts).map(([k, v]) => `${k} ${v}`).join(' · '));
    const sc = bench?.scenarios as Record<string, any> | undefined;
    const three = sc && Object.values(sc).find((x: any) => x.scenario?.startsWith('S03'));
    if (three) {
      const vals = three.rows.map((r: any) => r.si_sdri).filter((v: any) => v != null);
      if (vals.length) row('3-speaker SI-SDRi (synthetic S03)', `${fmt.db(vals.reduce((a: number, b: number) => a + b, 0) / vals.length)} dB`);
    }
    p.append(h('div', { style: `font-family:var(--font-mono);font-size:${fs(1.2)};color:#a9aba4` },
      `Session: ${s.classification} media. SI-SDRi needs clean references, so it only exists for synthetic benchmark mixtures.`));
    return p;
  }

  async function exportAssets() {
    if (!session) return;
    try {
      const { job } = await api.production(session.id, { include_embeddings: embChk.checked, include_frames: true });
      toast('Exporting production assets…');
      const j = await waitJob(job.id, (x) => { expBtn.textContent = `EXPORT ${Math.round(x.progress * 100)}%`; });
      expBtn.textContent = 'EXPORT ASSETS';
      toast(j.status === 'done' ? `Assets written to production_assets/${session.id}/` : `Export ${j.status}: ${j.error || ''}`, j.status === 'done' ? 'ok' : 'err', 8000);
    } catch (e) { expBtn.textContent = 'EXPORT ASSETS'; toast((e as Error).message, 'err'); }
  }

  async function exportMix() {
    if (!session || !mixer) return;
    try {
      mp4Btn.textContent = 'RENDERING…';
      const snap = mixer.snapshot();
      const r = await api.mix(session.id, { ...snap, video: true });
      if (r.mp4) download(api.file(session.id, r.mp4), `${session.name}-phantom-mix.mp4`);
      else download(api.file(session.id, r.wav), `${session.name}-phantom-mix.wav`);
    } catch (e) { toast((e as Error).message, 'err'); }
    mp4Btn.textContent = 'EXPORT MIX MP4';
  }

  function onKey(e: KeyboardEvent) {
    if ((e.target as HTMLElement)?.tagName === 'SELECT' || (e.target as HTMLElement)?.tagName === 'INPUT') return;
    const k = e.key.toLowerCase();
    if (k === ' ') { e.preventDefault(); togglePlay(); }
    else if (k === 'arrowleft' && mixer) mixer.seek(Math.max(0, mixer.position() - 5));
    else if (k === 'arrowright' && mixer) mixer.seek(mixer.position() + 5);
    else if (/^[1-6]$/.test(k) && mixer && mixer.keys().includes(k)) { const s = mixer.state(k); mixer.restoreAll(); if (!s.solo) mixer.soloOnly(k); render(); }
    else if (k === '0' && mixer) { mixer.restoreAll(); mixer.setBypass(false); render(); }
    else if (k === 'o' && mixer) { mixer.setBypass(!mixer.bypass); render(); }
    else if (k === 'l') { layout = LAYOUTS[(LAYOUTS.indexOf(layout) + (e.shiftKey ? LAYOUTS.length - 1 : 1)) % LAYOUTS.length]; layoutSel.value = layout; render(); }
    else if (k === 'p') { portrait = !portrait; render(); }
    else if (k === 'g') { guides = !guides; render(); }
    else if (k === 'c') { fitMode = fitMode === 'cover' ? 'contain' : 'cover'; render(); }
    else if (k === 'h') root.classList.toggle('ui-hidden');
    else if (k === 'f') void (document.fullscreenElement ? document.exitFullscreen() : root.requestFullscreen());
  }
  window.addEventListener('keydown', onKey);
  const onResize = () => render();
  window.addEventListener('resize', onResize);
  void init();
  void fitCanvas;

  return {
    el: root,
    dispose() {
      disposed = true;
      cancelAnimationFrame(raf); clearInterval(cropTimer);
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('resize', onResize);
      mixer?.dispose();
      shell?.classList.remove('prod-mode');
    },
  };
}

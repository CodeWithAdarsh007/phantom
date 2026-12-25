import { api, type Session, type Identity } from '../services/api';
import { h, clear, fmt, speakerColor } from '../services/dom';
import { drawSpectrogram, fitCanvas } from '../components/canvas';
import { getCurrentSession, setCurrentSession } from '../services/state';
import type { Page } from './videolab';

export function signalLab(params: URLSearchParams): Page {
  const root = h('div', { class: 'page' });
  let disposed = false;
  root.append(h('div', { class: 'page-title' }, h('h1', null, 'Signal Lab'),
    h('span', { class: 'sub' }, 'what the models actually received and produced — real arrays from one session, no invented activations')));
  const picker = h('select', { class: 'input' }) as HTMLSelectElement;
  const body = h('div', { class: 'stack' });
  root.append(h('div', { class: 'toolbar' }, h('div', { class: 'field' }, h('label', null, 'Session'), picker)), body);

  async function init() {
    const { sessions } = await api.sessions();
    const ready = sessions.filter((s) => s.status === 'ready');
    clear(picker);
    ready.forEach((s) => picker.append(h('option', { value: s.id }, `${s.name} · ${fmt.time(s.duration)}`)));
    const want = params.get('session') || getCurrentSession();
    if (want && ready.some((s) => s.id === want)) picker.value = want;
    picker.onchange = () => { setCurrentSession(picker.value); void load(picker.value); };
    if (picker.value) void load(picker.value);
    else body.append(h('div', { class: 'empty' }, h('h3', null, 'No processed session'), 'Process a video in the Video Lab first.'));
  }

  async function load(id: string) {
    clear(body);
    const s: Session = await api.session(id);
    if (disposed) return;
    const speakers = s.speakers || [];
    const [sync, idn, events] = await Promise.all([
      api.json<any>(id, 'sync').catch(() => null), api.json<Identity>(id, 'identity').catch(() => null), api.json<any>(id, 'events').catch(() => null)]);

    // ---- spectrograms
    const rows = h('div', { class: 'panel dark' }, h('div', { class: 'panel-head' }, h('h2', null, 'Spectrograms'),
      h('span', { class: 'tag' }, 'STFT 32 ms Hann / 10 ms hop · 0–8 kHz · dBFS −90…0')));
    const tracksList = [{ key: 'original', label: 'Original mix', color: '#EAECE7' },
      ...speakers.map((sp) => ({ key: String(sp.index), label: sp.name, color: sp.color })),
      { key: 'residual', label: 'Residual', color: '#FF6464' }];
    for (const t of tracksList) {
      const c = h('canvas') as HTMLCanvasElement;
      rows.append(h('div', { class: 'sig-row' }, h('div', { class: 'sig-lbl', style: `color:${t.color}` }, t.label,
        t.key === 'residual' ? h('span', { class: 'note' }, 'mix − Σ speakers: noise + errors') : null), c));
      api.spectrogram(id, t.key, false, 1400).then((r) => { if (!disposed) drawSpectrogram(c, r.db, r.meta.floor_db); }).catch(() => undefined);
    }

    // ---- mouth crops
    const crops = h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'Mouth crops fed to Falcon'),
      h('span', { class: 'tag' }, '96×96 grayscale · model centre-crops 88×88 · one tile per second')));
    const cb = h('div', { class: 'panel-body grid' });
    crops.append(cb);
    for (const sp of speakers) {
      const img = h('img', { class: 'crop-strip', alt: `${sp.name} mouth crops` }) as HTMLImageElement;
      fetch(`/api/sessions/${id}/crop_preview?speaker=${sp.index}&every=25`, { method: 'POST' }).then(async (r) => {
        if (!r.ok) { img.replaceWith(h('div', { class: 'notice warn' }, 'Mouth crops were deleted for this session.')); return; }
        img.src = URL.createObjectURL(await r.blob());
      });
      cb.append(h('div', null, h('div', { class: 'mono', style: `font-weight:700;border-left:8px solid ${sp.color};padding-left:6px` },
        `${sp.name} · face visible ${fmt.pct(sp.visible_fraction)} · tracklets ${sp.tracklets.join('+')}`), h('div', { class: 'scroll-x' }, img)));
    }

    // ---- sync
    const syncPanel = h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'Audio–video synchronisation'), h('span', { class: 'tag' }, 'measured from decoded timestamps')));
    const sb = h('div', { class: 'panel-body grid' });
    syncPanel.append(sb);
    if (sync) {
      const sm = sync.summary;
      sb.append(h('div', { class: 'metrics' },
        mt('Container A/V offset', `${(sm.container_offset_s * 1000).toFixed(1)} ms`, 'audio start − video start'),
        mt('Frame interval', `${sm.frame_interval_ms_median} ms`, `σ ${sm.frame_interval_ms_std} ms · ${sm.measured_fps} fps`),
        mt('Slot error', `${sm.slot_error_ms_mean} ms`, `max ${sm.slot_error_ms_max} ms`),
        mt('Dropped-frame gaps', String(sm.dropped_frame_gaps), 'intervals > 1.5× median'),
        mt('Duplicated slots', String(sm.duplicated_slots), 'slots reusing a frame'),
        mt('Slots without video', String(sm.slots_without_video), `of ${sm.n_slots}`)));
      const c = h('canvas', { class: 'canvas-box', style: 'height:120px' }) as HTMLCanvasElement;
      sb.append(c, h('div', { class: 'legend' }, h('span', null, h('i', { style: 'background:#76B8FF' }), 'frame interval (ms)'),
        h('span', null, h('i', { style: 'background:#D7FF38' }), 'slot→frame timestamp error (ms)'), h('span', null, sm.variable_frame_rate ? 'VARIABLE frame rate detected' : 'constant frame rate')));
      requestAnimationFrame(() => drawSync(c, sync.frame_times_ms, sync.slot_error_ms));
    }
    // ---- windows
    const ex = s.extraction!;
    const winC = h('canvas', { class: 'canvas-box', style: 'height:70px' }) as HTMLCanvasElement;
    const winPanel = h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'Model windows'), h('span', { class: 'tag' }, `${ex.windows.length} passes per speaker · ${ex.chunk_seconds} s kept + ${ex.context_seconds} s causal context`)),
      h('div', { class: 'panel-body' }, winC, h('div', { class: 'legend' }, h('span', null, h('i', { style: 'background:#3a3a36' }), 'left context (fed, discarded)'), h('span', null, h('i', { style: 'background:#D7FF38' }), 'kept output'))));
    requestAnimationFrame(() => drawWindows(winC, ex.windows, s.duration * 16000));

    // ---- identity
    const idPanel = h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'Voice consistency (WeSpeaker)'), h('span', { class: 'tag' }, idn?.available ? `${idn.segment_seconds}s segments` : 'not available')));
    const ib = h('div', { class: 'panel-body grid' });
    idPanel.append(ib);
    if (idn?.available && idn.timeline) {
      ib.append(h('div', { class: 'idline' }, ...idn.timeline.map((row, i) => h('div', { class: 'idrow' },
        h('span', { style: `border-left:8px solid ${speakerColor(i + 1)};padding-left:6px` }, speakers[i]?.name || `Speaker ${i + 1}`),
        h('div', { class: 'idcells' }, ...row.map((r) => h('span', { class: `state-${r.state}`, title: `${r.t0}s ${r.state}${r.self != null ? ` self ${r.self} margin ${r.margin} best #${r.best}` : ''}` })))))),
      h('div', { class: 'legend' }, ...['VERIFIED', 'UNCERTAIN', 'MISMATCH', 'SILENT'].map((k) => h('span', null, h('i', { class: `state-${k}` }), k === 'VERIFIED' ? 'CONSISTENT' : k)),
        h('span', { class: 'mono', style: 'font-size:12px' }, 'consistent = similar to this channel\'s own session voiceprint (uncalibrated); not identity verification')));
      const sim = idn.voiceprint_similarity || [];
      ib.append(h('div', { class: 'cols-2' },
        h('div', null, h('div', { class: 'mono', style: 'font-weight:700' }, 'Voiceprint cosine similarity'),
          h('table', { class: 'tbl matrix' }, h('tr', null, h('th', null, ''), ...sim.map((_, j) => h('th', null, `#${j + 1}`))),
            ...sim.map((r, i) => h('tr', null, h('th', null, `#${i + 1}`), ...r.map((v, j) => h('td', { style: i === j ? 'background:#DCDED7' : v > 0.5 ? 'background:#FF6464' : '' }, v.toFixed(2)))))),
          h('div', { class: 'note' }, `enrolment audio: ${(idn.enroll_seconds || []).map((x) => x + ' s').join(' · ')} (face visible + track active)`)),
        h('div', null, h('div', { class: 'mono', style: 'font-weight:700' }, 'Embedding map'), (() => {
          const c = h('canvas', { class: 'canvas-box', style: 'height:220px;background:#fff' }) as HTMLCanvasElement;
          requestAnimationFrame(() => drawScatter(c, idn.projection?.points || []));
          return c;
        })(), h('div', { class: 'note' }, idn.projection?.method || ''))));
    } else ib.append(h('div', { class: 'notice warn' }, idn?.error || 'Voiceprints were deleted or WeSpeaker is not installed.'));

    // ---- cross track + events
    const xs = s.cross_track_similarity || [];
    const evPanel = h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'Tracking + separation diagnostics')),
      h('div', { class: 'panel-body grid' },
        h('div', { class: 'mono', style: 'font-weight:700' }, 'Cross-track similarity |corr| (indicator of shared content, not a leakage measurement)'),
        h('table', { class: 'tbl matrix' }, ...xs.map((r, i) => h('tr', null, h('th', null, `#${i + 1}`), ...r.map((v, j) => h('td', { style: i !== j && v > 0.3 ? 'background:#FF6464' : '' }, v.toFixed(3)))))),
        h('div', { class: 'metrics' },
          mt('Faces per frame', ((s.tracking as any)?.faces_detected_hist || []).map((n: number, k: number) => `${k}:${n}`).join(' '), 'frames with k faces'),
          mt('Track merges', String(((s.tracking as any)?.merges || []).length), 'tracklets re-joined by appearance'),
          mt('Landmarks', `${(s.tracking as any)?.landmarks_ms_mean} ms`, 'per analysed frame (YuNet + 478 pts)'),
          mt('Residual level', s.residual ? `${s.residual.rms_db} dB` : '—', 'mix − Σ speakers')),
        events ? h('div', { class: 'scroll-x', style: 'max-height:200px;overflow-y:auto' }, h('table', { class: 'tbl' },
          h('tr', null, h('th', null, 't (s)'), h('th', null, 'event'), h('th', null, 'track'), h('th', null, 'detail')),
          ...events.events.slice(0, 200).map((e: any) => h('tr', null, h('td', { class: 'num' }, e.t), h('td', null, e.event), h('td', { class: 'num' }, e.track), h('td', null, e.appearance_distance ?? ''))))) : null));

    body.append(rows, h('div', { class: 'cols-2' }, crops, syncPanel), h('div', { class: 'cols-2' }, winPanel, evPanel), idPanel);
  }

  function mt(k: string, v: string, n: string) {
    return h('div', { class: 'metric' }, h('div', { class: 'k' }, k), h('div', { class: 'v', style: 'font-size:20px' }, v), h('div', { class: 'n' }, n));
  }

  function drawSync(c: HTMLCanvasElement, frames: number[], errs: (number | null)[]) {
    const ctx = fitCanvas(c), w = c.clientWidth, hh = c.clientHeight;
    ctx.fillStyle = '#181818'; ctx.fillRect(0, 0, w, hh);
    const iv = frames.slice(1).map((t, i) => t - frames[i]);
    const maxI = Math.max(60, ...iv);
    ctx.fillStyle = '#76B8FF';
    iv.forEach((v, i) => { const x = (i / iv.length) * w; const y = hh - (v / maxI) * (hh - 10); ctx.fillRect(x, y, Math.max(1, w / iv.length), 2); });
    ctx.fillStyle = '#D7FF38';
    const maxE = Math.max(20, ...errs.map((e) => e ?? 0));
    errs.forEach((e, i) => { if (e == null) { ctx.fillStyle = '#FF6464'; ctx.fillRect((i / errs.length) * w, 0, 2, hh); ctx.fillStyle = '#D7FF38'; return; }
      const x = (i / errs.length) * w; const y = hh - (e / maxE) * (hh - 10); ctx.fillRect(x, y, Math.max(1, w / errs.length), 2); });
    ctx.fillStyle = '#EAECE7'; ctx.font = '11px IBM Plex Mono'; ctx.fillText(`interval max ${maxI.toFixed(0)} ms · error max ${maxE.toFixed(0)} ms`, 6, 14);
  }

  function drawWindows(c: HTMLCanvasElement, wins: { input: number[]; kept: number[] }[], total: number) {
    const ctx = fitCanvas(c), w = c.clientWidth, hh = c.clientHeight;
    ctx.fillStyle = '#181818'; ctx.fillRect(0, 0, w, hh);
    const rowH = Math.max(6, Math.min(16, (hh - 10) / Math.max(1, wins.length)));
    wins.forEach((win, i) => {
      const y = 5 + i * rowH;
      ctx.fillStyle = '#3a3a36'; ctx.fillRect((win.input[0] / total) * w, y, ((win.input[1] - win.input[0]) / total) * w, rowH - 2);
      ctx.fillStyle = '#D7FF38'; ctx.fillRect((win.kept[0] / total) * w, y, ((win.kept[1] - win.kept[0]) / total) * w, rowH - 2);
    });
  }

  function drawScatter(c: HTMLCanvasElement, pts: { speaker: number; kind: string; x: number; y: number }[]) {
    const ctx = fitCanvas(c), w = c.clientWidth, hh = c.clientHeight;
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, hh);
    if (!pts.length) return;
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const px = (x: number) => 16 + ((x - x0) / (x1 - x0 || 1)) * (w - 32), py = (y: number) => 16 + ((y - y0) / (y1 - y0 || 1)) * (hh - 32);
    for (const p of pts) {
      ctx.fillStyle = speakerColor(p.speaker); ctx.strokeStyle = '#181818'; ctx.lineWidth = 2;
      if (p.kind === 'voiceprint') { ctx.fillRect(px(p.x) - 8, py(p.y) - 8, 16, 16); ctx.strokeRect(px(p.x) - 8, py(p.y) - 8, 16, 16); }
      else { ctx.beginPath(); ctx.arc(px(p.x), py(p.y), 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); }
    }
    ctx.fillStyle = '#181818'; ctx.font = '11px IBM Plex Mono'; ctx.fillText('■ voiceprint  ● 3 s segment', 8, hh - 6);
  }

  void init();
  return { el: root, dispose() { disposed = true; } };
}

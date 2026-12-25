import { api, waitJob, type Session, type Tracks, type Identity } from '../services/api';
import { h, clear, toast, fmt, download } from '../services/dom';
import { RealityMixer } from '../audio/mixer';
import { drawWaveform, drawOverlay } from '../components/canvas';
import { setCurrentSession, getCurrentSession, prefs } from '../services/state';

export interface Page { el: HTMLElement; dispose(): void }

export function videoLab(params: URLSearchParams): Page {
  const root = h('div', { class: 'page vlab' });
  let mixer: RealityMixer | null = null;
  let raf = 0;
  let pollTimer = 0;
  let disposed = false;
  let session: Session | null = null;
  let tracks: Tracks | null = null;
  let waves: { peaks: Record<string, number[]>; level_db_100ms: Record<string, number[]> } | null = null;
  let identity: Identity | null = null;
  let hits: { key: string; x: number; y: number; w: number; h: number }[] = [];
  const overlayOpts = { lips: false, mouthBox: false, boxes: true };

  const library = h('div', { class: 'panel vlab-lib' });
  const work = h('div', { class: 'vlab-work' });
  root.append(
    h('div', { class: 'page-title' }, h('h1', null, 'Video Lab'),
      h('span', { class: 'sub' }, 'Upload a recording of people talking · PHANTOM extracts every visible voice · mix them like a console')),
    h('div', { class: 'vlab-grid' }, library, work),
  );

  // ------------------------------------------------------------------ library + upload
  async function renderLibrary() {
    const { sessions, jobs } = await api.sessions().catch(() => ({ sessions: [], jobs: [] }));
    if (disposed) return;
    clear(library);
    const file = h('input', { type: 'file', accept: '.mp4,.mov,.mkv,.webm,.m4v,.wav,.m4a,.mpg,.avi', class: 'hidden' }) as HTMLInputElement;
    const name = h('input', { class: 'input', placeholder: 'session name (optional)', maxlength: '120' }) as HTMLInputElement;
    const maxSp = h('select', { class: 'input' }, ...[1, 2, 3, 4, 5, 6].map((n) => h('option', { value: String(n), selected: n === 3 }, `${n}`))) as HTMLSelectElement;
    const enh = h('input', { type: 'checkbox' }) as HTMLInputElement;
    const offset = h('input', { class: 'input', type: 'number', value: '0', step: '10', style: 'width:90px' }) as HTMLInputElement;
    const drop = h('div', { class: 'drop', tabindex: '0', role: 'button', 'aria-label': 'Upload a video' },
      h('div', { class: 'drop-big' }, 'DROP VIDEO'),
      h('div', { class: 'drop-small mono' }, 'MP4 · MOV · MKV · WEBM — or click to choose'),
    );
    const upload = async (f: File) => {
      const fd = new FormData();
      fd.append('file', f); fd.append('name', name.value || f.name); fd.append('max_speakers', maxSp.value);
      fd.append('enhancement', String(enh.checked)); fd.append('av_offset_ms', offset.value || '0'); fd.append('device', prefs.device());
      drop.classList.add('busy');
      drop.querySelector('.drop-big')!.textContent = 'UPLOADING…';
      try {
        const r = await api.upload(fd);
        toast(r.cache_hit ? 'Same file + settings already processed — reusing the cached result.' : 'Uploaded. Processing started.', 'ok');
        setCurrentSession(r.session.id);
        await renderLibrary();
        await openSession(r.session.id);
      } catch (e) {
        toast(`Upload refused: ${(e as Error).message}`, 'err', 8000);
      } finally {
        drop.classList.remove('busy');
        drop.querySelector('.drop-big')!.textContent = 'DROP VIDEO';
      }
    };
    drop.addEventListener('click', () => file.click());
    drop.addEventListener('keydown', (e) => { if ((e as KeyboardEvent).key === 'Enter') file.click(); });
    drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('over'));
    drop.addEventListener('drop', (e) => {
      e.preventDefault(); drop.classList.remove('over');
      const f = (e as DragEvent).dataTransfer?.files?.[0];
      if (f) void upload(f);
    });
    file.addEventListener('change', () => { if (file.files?.[0]) void upload(file.files[0]); file.value = ''; });
    library.append(
      h('div', { class: 'panel-head' }, h('h2', null, 'New recording'), h('span', { class: 'tag' }, 'stays on this computer')),
      h('div', { class: 'panel-body' }, drop, file,
        h('div', { class: 'upload-opts' },
          h('div', { class: 'field' }, h('label', null, 'Name'), name),
          h('div', { class: 'row2' },
            h('div', { class: 'field' }, h('label', null, 'Max speakers'), maxSp),
            h('div', { class: 'field' }, h('label', { title: 'Shift the video against the audio if the camera is out of sync' }, 'A/V offset ms'), offset)),
          h('label', { class: 'check' }, enh, h('span', null, 'Also run DeepFilterNet3 noise suppression (A/B later)')),
        )),
      h('div', { class: 'panel-head' }, h('h2', null, 'Sessions'), h('span', { class: 'tag' }, `${sessions.length}`)),
      h('div', { class: 'sess-list' },
        sessions.length ? sessions.map((s) => {
          const job = jobs.find((j) => j.target === s.id);
          return h('button', {
            class: `sess ${session?.id === s.id ? 'on' : ''}`,
            onclick: () => { setCurrentSession(s.id); void openSession(s.id); renderLibrary(); },
          },
          h('span', { class: 'sess-name' }, s.name),
          h('span', { class: 'sess-meta mono' },
            `${fmt.time(s.duration)} · ${s.n_speakers || '–'} spk · `,
            h('span', { class: `badge ${s.status === 'ready' ? 'lime' : s.status === 'failed' ? 'red' : 'blue'}` }, job ? `${Math.round(job.progress * 100)}%` : s.status),
            ' ', h('span', { class: `badge ${classBadge(s.classification)}` }, classBadge(s.classification))));
        }) : h('div', { class: 'empty small' }, h('h3', null, 'No sessions yet'), 'Upload a recording above.')),
    );
  }

  // ------------------------------------------------------------------ session workspace
  async function openSession(id: string) {
    cancelAnimationFrame(raf);
    clearTimeout(pollTimer);
    mixer?.dispose(); mixer = null;
    tracks = null; waves = null; identity = null;
    let s: Session;
    try { s = await api.session(id); } catch { clear(work); work.append(emptyState()); return; }
    if (disposed) return;
    session = s;
    if (s.status !== 'ready') { renderProcessing(s); return; }
    clear(work);
    work.append(h('div', { class: 'panel loading' }, h('div', { class: 'panel-body mono' }, 'Loading audio tracks…')));
    try {
      const [t, w, idn] = await Promise.all([
        api.json<Tracks>(id, 'tracks'), api.json<typeof waves>(id, 'waveforms'),
        api.json<Identity>(id, 'identity').catch(() => null),
      ]);
      tracks = t; waves = w; identity = idn;
      mixer = new RealityMixer();
      const enhAvail = !!s.enhancement?.available;
      const [orig, origEnh] = await Promise.all([
        mixer.decode(api.file(id, 'audio/original_mix.wav')),
        enhAvail ? mixer.decode(api.file(id, 'audio/enhanced/original_mix.wav')).catch(() => null) : Promise.resolve(null),
      ]);
      mixer.setOriginal(orig, origEnh);
      for (const sp of s.speakers || []) {
        const raw = await mixer.decode(api.file(id, `audio/speaker_${String(sp.index).padStart(2, '0')}.wav`));
        const enh = enhAvail ? await mixer.decode(api.file(id, `audio/enhanced/speaker_${String(sp.index).padStart(2, '0')}.wav`)).catch(() => null) : null;
        mixer.addChannel(String(sp.index), raw, enh);
      }
    } catch (e) {
      clear(work);
      work.append(h('div', { class: 'notice err' }, h('b', null, 'Could not load session'), (e as Error).message));
      return;
    }
    if (disposed) { mixer.dispose(); return; }
    renderWorkspace(s);
  }

  function emptyState() {
    return h('div', { class: 'empty hero-empty' },
      h('div', { class: 'hero-big' }, 'THREE PEOPLE.', h('br'), 'ONE MICROPHONE.', h('br'), h('span', { class: 'hl' }, 'PICK A VOICE.')),
      h('p', { class: 'mono' }, 'Drop a video of people talking at the camera. PHANTOM finds each face, reads each mouth, and extracts each voice into its own fader.'),
      h('p', { class: 'mono muted' }, 'Tip: faces turned to the camera, mouths visible, ~1–3 m away. Wear headphones when listening.'));
  }

  function renderProcessing(s: Session) {
    clear(work);
    const bar = h('i', { style: 'width:0%' });
    const label = h('span', null, 'queued');
    const stage = h('div', { class: 'mono proc-stage' }, '—');
    const job = s.jobs?.find((j) => ['queued', 'running'].includes(j.status));
    const cancelBtn = h('button', { class: 'btn danger', disabled: !job, onclick: async () => {
      if (!job) return;
      await api.cancel(job.id).catch((e) => toast(e.message, 'err'));
      toast('Cancelling — the current model chunk finishes first.');
    } }, 'Cancel processing');
    const stages = ['probe', 'decode', 'preview', 'tracking', 'extract', 'derive'];
    const stageEls = stages.map((x) => h('div', { class: 'pstage', dataset: { s: x } }, x));
    work.append(h('div', { class: 'panel proc' },
      h('div', { class: 'panel-head' }, h('h2', null, s.name), h('span', { class: 'tag' }, s.status.toUpperCase())),
      h('div', { class: 'panel-body' },
        s.status === 'failed' || s.status === 'cancelled'
          ? h('div', { class: `notice ${s.status === 'failed' ? 'err' : 'warn'}` }, h('b', null, s.status), s.error || '')
          : null,
        h('div', { class: 'pstages' }, ...stageEls),
        h('div', { class: 'progress' }, bar, label), stage,
        h('div', { class: 'btn-row', style: 'margin-top:12px' }, cancelBtn,
          (s.status === 'failed' || s.status === 'cancelled') ? h('button', { class: 'btn primary', onclick: async () => {
            await api.reprocess(s.id, {}); void openSession(s.id);
          } }, 'Process again') : null,
          h('button', { class: 'btn', onclick: async () => {
            if (!confirm('Delete this session and every file derived from it?')) return;
            await api.remove(s.id); session = null; clear(work); work.append(emptyState()); void renderLibrary();
          } }, 'Delete')),
        h('p', { class: 'mono muted', style: 'margin-top:12px' }, 'Processing order: decode → aligned preview → face tracking (YuNet + MediaPipe) → Falcon once per speaker (shared weights, MPS) → voiceprints. Changing a volume later never re-runs the model.'),
      )));
    if (job) {
      void waitJob(job.id, (j) => {
        if (disposed) return;
        bar.style.width = `${Math.round(j.progress * 100)}%`;
        label.textContent = `${Math.round(j.progress * 100)}% · ${j.elapsed.toFixed(0)} s`;
        stage.textContent = j.text || j.stage;
        const si = stages.indexOf(j.stage);
        stageEls.forEach((el, i) => el.classList.toggle('done', i < si || j.status === 'done'));
        stageEls.forEach((el, i) => el.classList.toggle('now', i === si && j.status === 'running'));
      }).then((j) => {
        if (disposed) return;
        if (j.status === 'done') toast('Extraction finished.', 'ok');
        else if (j.status === 'cancelled') toast('Processing cancelled.');
        else toast(`Processing failed: ${j.error}`, 'err', 9000);
        void renderLibrary();
        void openSession(s.id);
      });
    }
  }

  function renderWorkspace(s: Session) {
    clear(work);
    const m = mixer!;
    const speakers = s.speakers || [];
    const names: Record<string, string> = {}, colors: Record<string, string> = {};
    speakers.forEach((sp) => { names[String(sp.index)] = sp.name; colors[String(sp.index)] = sp.color; });

    // ---------- video
    const video = h('video', { class: 'vid', src: api.file(s.id, 'preview.mp4'), playsinline: true, preload: 'auto', muted: true }) as HTMLVideoElement;
    const overlay = h('canvas', { class: 'ovl' }) as HTMLCanvasElement;
    const stageBox = h('div', { class: 'stage' }, video, overlay,
      h('div', { class: 'stage-hint mono' }, 'click a face to solo · click again to hear everyone'));
    m.attachVideo(video);
    overlay.addEventListener('click', (e) => {
      const r = overlay.getBoundingClientRect();
      const x = e.clientX - r.left, y = e.clientY - r.top;
      const hit = hits.find((b) => x >= b.x && x <= b.x + b.w && y >= b.y - 30 && y <= b.y + b.h);
      if (!hit) return;
      const st = m.state(hit.key);
      if (st.solo && m.keys().filter((k) => m.state(k).solo).length === 1) m.restoreAll(); else m.soloOnly(hit.key);
      if (m.bypass) m.setBypass(false);
      syncUI();
    });

    // ---------- transport
    const playBtn = h('button', { class: 'btn primary big tp-play', onclick: () => (m.isPlaying() ? m.pause() : void m.play()) }, 'PLAY');
    const timeEl = h('span', { class: 'mono tp-time' }, '0:00.0');
    const seek = h('input', { type: 'range', class: 'fader tp-seek', min: '0', max: String(m.duration), step: '0.01', value: '0', 'aria-label': 'Seek' }) as HTMLInputElement;
    seek.addEventListener('input', () => m.seek(parseFloat(seek.value)));
    const abBtn = h('button', { class: 'btn', title: 'A/B: hear the original microphone mixture (keeps position)', onclick: () => { m.setBypass(!m.bypass); syncUI(); } }, 'ORIGINAL');
    const enhBtn = h('button', { class: 'btn', title: 'DeepFilterNet3 residual-noise suppression (A/B)', onclick: async () => {
      if (!m.hasEnhanced()) {
        enhBtn.textContent = 'ENHANCING…'; (enhBtn as HTMLButtonElement).disabled = true;
        try {
          const r = await api.enhance(s.id);
          const j = await waitJob(r.job.id, () => undefined);
          if (j.status !== 'done') throw new Error(j.error || j.status);
          for (const sp of speakers) m.setEnhancedBuffer(String(sp.index), await m.decode(api.file(s.id, `audio/enhanced/speaker_${String(sp.index).padStart(2, '0')}.wav`)));
          m.setEnhancedBuffer('original', await m.decode(api.file(s.id, 'audio/enhanced/original_mix.wav')));
          toast('DeepFilterNet3 finished. Toggle to compare.', 'ok');
        } catch (e) { toast(`Enhancement failed: ${(e as Error).message}`, 'err'); }
        (enhBtn as HTMLButtonElement).disabled = false;
      }
      m.setEnhanced(!m.enhanced); syncUI();
    } }, 'NOISE SUPPRESS');
    const rate = h('select', { class: 'input', title: 'Playback speed (pitch changes)', onchange: (e: Event) => m.setRate(parseFloat((e.target as HTMLSelectElement).value)) },
      ...[0.5, 0.75, 1, 1.25, 1.5].map((r) => h('option', { value: String(r), selected: r === 1 }, `${r}×`))) as HTMLSelectElement;
    const lipsBtn = h('button', { class: 'btn small', onclick: () => { overlayOpts.lips = !overlayOpts.lips; lipsBtn.classList.toggle('on', overlayOpts.lips); } }, 'LIPS');
    const mouthBtn = h('button', { class: 'btn small', onclick: () => { overlayOpts.mouthBox = !overlayOpts.mouthBox; mouthBtn.classList.toggle('on', overlayOpts.mouthBox); } }, 'MOUTH CROP');
    const boxesBtn = h('button', { class: 'btn small on', onclick: () => { overlayOpts.boxes = !overlayOpts.boxes; boxesBtn.classList.toggle('on', overlayOpts.boxes); } }, 'BOXES');
    const transport = h('div', { class: 'transport' }, playBtn, timeEl, seek,
      h('div', { class: 'tp-right' }, abBtn, enhBtn, rate));

    // ---------- mixer channels
    const strips: Record<string, { root: HTMLElement; wave: HTMLCanvasElement; fader: HTMLInputElement; pct: HTMLElement; mute: HTMLElement; solo: HTMLElement; meter: HTMLElement; state: HTMLElement }> = {};
    const chanEls = speakers.map((sp) => {
      const key = String(sp.index);
      const wave = h('canvas', { class: 'ch-wave', title: 'click to seek' }) as HTMLCanvasElement;
      wave.addEventListener('click', (e) => {
        const r = wave.getBoundingClientRect();
        m.seek(((e.clientX - r.left) / r.width) * m.duration);
      });
      const fader = h('input', { type: 'range', class: 'fader', min: '0', max: '200', step: '1', value: '100', 'aria-label': `${sp.name} volume` }) as HTMLInputElement;
      const pct = h('span', { class: 'ch-pct mono' }, '100%');
      fader.addEventListener('input', () => { m.set(key, { gain: parseInt(fader.value) / 100 }); syncUI(); });
      fader.addEventListener('dblclick', () => { m.set(key, { gain: 1 }); syncUI(); });
      const mute = h('button', { class: 'btn small ch-m', title: 'Mute', onclick: () => { m.set(key, { mute: !m.state(key).mute }); syncUI(); } }, 'M');
      const solo = h('button', { class: 'btn small ch-s', title: 'Solo', onclick: () => { m.set(key, { solo: !m.state(key).solo }); if (m.bypass) m.setBypass(false); syncUI(); } }, 'S');
      const reset = h('button', { class: 'btn small', title: 'Reset this channel', onclick: () => { m.set(key, { gain: 1, mute: false, solo: false }); syncUI(); } }, 'R');
      const exportBtn = h('button', { class: 'btn small', title: 'Download this isolated track (WAV)', onclick: () => download(api.file(s.id, `audio/${m.enhanced && m.hasEnhanced() ? 'enhanced/' : ''}speaker_${key.padStart(2, '0')}.wav`), `${sp.name}.wav`) }, '↓ WAV');
      const nameEl = h('input', { class: 'ch-name', value: sp.name, maxlength: '40', 'aria-label': 'Speaker name' }) as HTMLInputElement;
      nameEl.addEventListener('change', async () => {
        await api.patch(s.id, { speakers: [{ index: sp.index, name: nameEl.value }] }).catch(() => undefined);
        names[key] = nameEl.value || sp.name;
      });
      const meter = h('i');
      const vf = sp.visible_fraction;
      const idCounts = identity?.timeline?.[sp.index - 1]?.reduce((a, r) => { a[r.state] = (a[r.state] || 0) + 1; return a; }, {} as Record<string, number>) || {};
      const stateEl = h('span', { class: 'badge' }, 'SILENT');
      const thumb = h('img', { class: 'ch-thumb', src: api.file(s.id, `analysis/thumbs/speaker_${key.padStart(2, '0')}.jpg`), alt: '' });
      const root = h('div', { class: 'chan', style: `--c:${sp.color}` },
        h('div', { class: 'ch-num' }, key.padStart(2, '0')),
        h('div', { class: 'ch-body' },
          h('div', { class: 'ch-top' }, thumb, nameEl, stateEl),
          wave,
          h('div', { class: 'ch-ctl' }, fader, pct, mute, solo, reset, exportBtn),
          h('div', { class: 'ch-foot mono' },
            h('span', { class: 'ch-meter' }, meter),
            h('span', null, `face visible ${fmt.pct(vf)}`),
            identity?.available ? h('span', { title: 'WeSpeaker consistency of 3 s segments with this channel\'s own session voiceprint (uncalibrated, not identity verification)' },
              `voice ✓${idCounts.VERIFIED || 0} ?${idCounts.UNCERTAIN || 0} ✗${idCounts.MISMATCH || 0}`) : null,
          )));
      strips[key] = { root, wave, fader, pct, mute, solo, meter, state: stateEl };
      return root;
    });
    const origWave = h('canvas', { class: 'ch-wave' }) as HTMLCanvasElement;
    const master = h('input', { type: 'range', class: 'fader', min: '0', max: '150', value: '100', 'aria-label': 'Master gain' }) as HTMLInputElement;
    const masterPct = h('span', { class: 'ch-pct mono' }, '100%');
    master.addEventListener('input', () => { m.setMaster(parseInt(master.value) / 100); masterPct.textContent = `${master.value}%`; });
    const limiterChk = h('input', { type: 'checkbox', checked: true }) as HTMLInputElement;
    limiterChk.addEventListener('change', () => m.setLimiter(limiterChk.checked));
    const outMeter = h('i');
    const origChan = h('div', { class: 'chan orig' },
      h('div', { class: 'ch-num' }, 'MIX'),
      h('div', { class: 'ch-body' },
        h('div', { class: 'ch-top' }, h('span', { class: 'ch-name static' }, 'Original microphone'), h('span', { class: 'badge black' }, 'A/B reference')),
        origWave,
        h('div', { class: 'ch-ctl' }, h('span', { class: 'mono lbl' }, 'MASTER'), master, masterPct,
          h('label', { class: 'check', title: 'Conservative limiter at −1 dBFS (protects headphones)' }, limiterChk, h('span', { class: 'mono' }, 'LIMIT')),
          h('button', { class: 'btn small primary', onclick: () => { m.restoreAll(); syncUI(); } }, 'RESTORE ALL')),
        h('div', { class: 'ch-foot mono' }, h('span', { class: 'ch-meter out' }, outMeter), h('span', null, 'output peak (after limiter)'))));

    const mixerPanel = h('div', { class: 'panel dark mixer' },
      h('div', { class: 'panel-head' }, h('h2', null, 'Multi-speaker mixer'),
        h('span', { class: 'tag' }, `${speakers.length} channels · gain changes are DSP only`)),
      h('div', { class: 'chans' }, ...chanEls, origChan));

    // ---------- metrics
    const ex = s.extraction!;
    const reg = (window as unknown as { __phantomRegistry?: Record<string, any> }).__phantomRegistry;
    const falconMb = reg?.models?.find((x: { id: string }) => x.id === 'falcon')?.size_bytes;
    const falconParams = reg?.models?.find((x: { id: string }) => x.id === 'falcon')?.params_total as number | undefined;
    const metrics = h('div', { class: 'metrics' },
      metric('Speakers', String(speakers.length), `${s.classification}`, 'lime'),
      metric('Falcon weights', falconMb ? `${fmt.mb(falconMb)} MB` : '—', falconParams ? `${(falconParams / 1e6).toFixed(2)} M params (counted at load)` : 'registry unavailable', ''),
      metric('Device', ex.device.toUpperCase(), `model load ${ex.model_load_s.toFixed(2)} s`, ''),
      metric('Inference / speaker', `${(ex.inference_ms_per_speaker.reduce((a, b) => a + b, 0) / ex.inference_ms_per_speaker.length / 1000).toFixed(2)} s`,
        `RTF ${ex.rtf_per_speaker.map((r) => r.toFixed(3)).join(' · ')}`, ''),
      metric('Processing total', `${Object.values(s.timings_s || {}).reduce((a, b) => a + b, 0).toFixed(1)} s`, `for ${fmt.time(s.duration)} of video (offline)`, ''),
      metric('A/V sync', s.sync ? `${(s.sync.slot_error_ms_mean as number).toFixed(1)} ms` : '—', s.sync ? `mean slot error · ${s.sync.measured_fps} fps measured` : '', ''),
    );

    // ---------- export
    const exportPanel = h('div', { class: 'panel exp' },
      h('div', { class: 'panel-head' }, h('h2', null, 'Export'), h('span', { class: 'tag' }, 'renders exactly the current mixer state')),
      h('div', { class: 'panel-body btn-row' },
        h('button', { class: 'btn primary', onclick: () => doExport(false) }, '↓ Mixed audio (WAV)'),
        h('button', { class: 'btn blue', onclick: () => doExport(true) }, '↓ Video with this mix (MP4)'),
        h('button', { class: 'btn', onclick: () => download(api.file(s.id, 'audio/original_mix.wav'), 'original_mix.wav') }, '↓ Original'),
        h('a', { class: 'btn violet', href: `#/production?session=${s.id}` }, 'Production mode →'),
        h('a', { class: 'btn', href: `#/signal?session=${s.id}` }, 'Signal Lab →'),
      ));

    async function doExport(video: boolean) {
      const snap = m.snapshot();
      toast(video ? 'Rendering video… (re-muxes the original picture)' : 'Rendering mix…');
      try {
        const r = await api.mix(s.id, { ...snap, video });
        download(api.file(s.id, video && r.mp4 ? r.mp4 : r.wav));
        const rep = r.report as { limited: boolean; peak: number };
        toast(`Exported. Peak ${rep.peak.toFixed(3)}${rep.limited ? ' (limiter engaged)' : ''}.`, 'ok');
      } catch (e) { toast(`Export failed: ${(e as Error).message}`, 'err'); }
    }

    const overlayCtl = h('div', { class: 'ovl-ctl' }, h('span', { class: 'mono lbl' }, 'OVERLAY'), boxesBtn, mouthBtn, lipsBtn);
    work.append(
      h('div', { class: 'vlab-main' },
        h('div', { class: 'panel dark stage-panel' },
          h('div', { class: 'panel-head' }, h('h2', null, s.name), h('div', { class: 'btn-row' },
            h('span', { class: `badge ${classBadge(s.classification)}`, title: s.classification === 'CONTROLLED COMPOSITE' ? 'Separately recorded takes, digitally layered and summed. Not a live multi-person recording.' : '' }, s.classification), overlayCtl)),
          stageBox, transport),
        mixerPanel),
      metrics, exportPanel,
    );

    const peaks = waves?.peaks || {};
    function syncUI() {
      playBtn.textContent = m.isPlaying() ? 'PAUSE' : 'PLAY';
      abBtn.classList.toggle('on', m.bypass);
      abBtn.textContent = m.bypass ? 'ORIGINAL ◉' : 'ORIGINAL';
      enhBtn.classList.toggle('on', m.enhanced);
      for (const [k, st] of Object.entries(strips)) {
        const c = m.state(k);
        st.fader.value = String(Math.round(c.gain * 100));
        st.pct.textContent = `${Math.round(c.gain * 100)}%`;
        st.mute.classList.toggle('on-red', c.mute);
        st.solo.classList.toggle('on', c.solo);
        const audible = !m.bypass && m.effectiveGain(k) > 0;
        st.root.classList.toggle('silent', !audible);
        st.root.classList.toggle('muted', c.mute);
      }
    }
    m.onChange = syncUI;
    syncUI();

    let lastSec = -1;
    const tick = () => {
      if (disposed) return;
      const pos = m.position();
      const p = m.duration ? pos / m.duration : 0;
      timeEl.textContent = `${fmt.time(pos)} / ${fmt.time(m.duration)}`;
      if (document.activeElement !== seek) seek.value = String(pos);
      const muted = new Set(m.keys().filter((k) => m.state(k).mute || (m.bypass ? false : m.effectiveGain(k) === 0)));
      const soloed = new Set(m.keys().filter((k) => m.state(k).solo));
      hits = overlayOpts.boxes ? drawOverlay(overlay, video, tracks, { t: pos, names, colors, muted, soloed, showLips: overlayOpts.lips, showMouthBox: overlayOpts.mouthBox }) : [];
      if (!overlayOpts.boxes) overlay.getContext('2d')!.clearRect(0, 0, overlay.width, overlay.height);
      for (const [k, st] of Object.entries(strips)) {
        drawWaveform(st.wave, peaks[k] || [], colors[k], { progress: p, dim: m.bypass || m.effectiveGain(k) === 0, scale: 1.6 });
        const lv = m.isPlaying() ? m.level(k) : 0;
        st.meter.style.width = `${Math.min(100, lv * 140)}%`;
        const sec = Math.floor(pos * 10);
        if (sec !== lastSec) {
          const lvl = waves?.level_db_100ms?.[k]?.[sec];
          const vis = tracks?.speakers[k]?.visible[Math.floor(pos * 25)];
          const label = vis ? (lvl != null && lvl > -42 ? 'ACTIVE' : 'SILENT') : 'OCCLUDED';
          st.state.textContent = label;
          st.state.className = `badge state-${label}`;
        }
      }
      lastSec = Math.floor(pos * 10);
      drawWaveform(origWave, peaks.original || [], '#EAECE7', { progress: p, dim: !m.bypass, scale: 1.2 });
      outMeter.style.width = `${Math.min(100, (m.isPlaying() ? m.level('out') : 0) * 110)}%`;
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);

    // keyboard shortcuts inside the lab
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).tagName === 'INPUT' && (e.target as HTMLInputElement).type !== 'range') return;
      if (e.code === 'Space') { e.preventDefault(); if (m.isPlaying()) m.pause(); else void m.play(); }
      else if (/^Digit[1-6]$/.test(e.code)) { const k = e.code.slice(5); if (m.keys().includes(k)) { m.soloOnly(k); if (m.bypass) m.setBypass(false); } }
      else if (e.code === 'Digit0') m.restoreAll();
      else if (e.code === 'KeyO') m.setBypass(!m.bypass);
      else if (e.code === 'ArrowLeft') m.seek(m.position() - 2);
      else if (e.code === 'ArrowRight') m.seek(m.position() + 2);
      else return;
      syncUI();
    };
    window.addEventListener('keydown', onKey);
    cleanupKey = () => window.removeEventListener('keydown', onKey);
  }
  let cleanupKey = () => undefined as void;

  function metric(k: string, v: string, n: string, cls: string) {
    return h('div', { class: `metric ${cls}` }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v), h('div', { class: 'n' }, n));
  }

  void renderLibrary();
  const sid = params.get('session') || getCurrentSession();
  if (sid) void openSession(sid); else work.append(emptyState());
  pollTimer = window.setInterval(() => { if (!disposed) void renderLibrary(); }, 5000) as unknown as number;

  return {
    el: root,
    dispose() {
      disposed = true;
      cancelAnimationFrame(raf);
      clearInterval(pollTimer);
      cleanupKey();
      mixer?.dispose();
    },
  };
}

/** Badge style for a session's data class: synthetic benchmark · controlled composite · real recording. */
export function classBadge(c: string | undefined): string {
  const v = String(c || '').toUpperCase();
  if (v.includes('SYNTH')) return 'synthetic';
  if (v.includes('COMPOSITE')) return 'composite';
  return 'real';
}

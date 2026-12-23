// Controlled experiments panel (Benchmark Arena): composite generator, results against clean references,
// A/B listening. Generation and evaluation run in backend.experiments, separate from inference.
import { api, waitJob } from '../services/api';
import { h, clear, fmt, toast } from '../services/dom';
import { RealityMixer } from '../audio/mixer';

const COLORS = ['#D7FF38', '#76B8FF', '#C3AEFF', '#FF6464', '#EAECE7', '#FFFFFF'];

export function experimentsPanel(): { el: HTMLElement; dispose(): void } {
  const el = h('div', { class: 'stack' });
  let ab: RealityMixer | null = null;
  let disposed = false;

  function met(k: string, v: string, n: string, cls = '') {
    return h('div', { class: `metric ${cls}` }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v), h('div', { class: 'n' }, n));
  }

  async function runJob(p: Promise<{ job: any }>, label: string, status: HTMLElement) {
    try {
      const r = await p;
      if (!r.job) { await render(); return; }
      await waitJob(r.job.id, (j) => { status.textContent = `${label} ${Math.round(j.progress * 100)}% · ${j.text || j.stage}`; });
      status.textContent = '';
      await render();
    } catch (e) { status.textContent = ''; toast(`${label}: ${(e as Error).message}`, 'err'); }
  }

  function generator(): HTMLElement {
    const files = h('input', { type: 'file', accept: 'video/*', multiple: true, class: 'input' }) as HTMLInputElement;
    const name = h('input', { class: 'input', value: 'controlled composite', maxlength: '80' }) as HTMLInputElement;
    const levels = h('select', { class: 'input' }, h('option', { value: 'natural' }, 'natural (as recorded)'), h('option', { value: 'equal' }, 'equal speech loudness')) as HTMLSelectElement;
    const gains = h('input', { class: 'input', placeholder: 'e.g. 0,-6,0', title: 'extra dB per take, in upload order' }) as HTMLInputElement;
    const noise = h('select', { class: 'input' }, h('option', { value: 'none' }, 'no added noise'), h('option', { value: 'pink' }, 'pink noise')) as HTMLSelectElement;
    const snr = h('input', { class: 'input', type: 'number', value: '10', step: '1', title: 'speech-to-noise ratio, dB' }) as HTMLInputElement;
    const status = h('span', { class: 'mono note' }, '');
    const go = h('button', { class: 'btn primary', onclick: () => {
      if (!files.files || files.files.length < 2) { toast('Choose 2–6 takes of the same static camera view', 'err'); return; }
      const fd = new FormData();
      Array.from(files.files).forEach((f) => fd.append('files', f));
      fd.append('name', name.value); fd.append('levels', levels.value); fd.append('gains_db', gains.value);
      fd.append('noise', noise.value); fd.append('snr_db', snr.value);
      void runJob(api.createExperiment(fd), 'generating', status);
    } }, 'GENERATE COMPOSITE');
    return h('details', { class: 'panel' },
      h('summary', { class: 'panel-head' }, h('h2', null, 'Experiment generator'), h('span', { class: 'tag' }, 'tripod takes → one controlled multi-speaker clip + clean references')),
      h('div', { class: 'panel-body grid' },
        h('p', { class: 'mono note' }, 'Film the same room from a fixed camera, one person per take, each in a different seat. PHANTOM aligns the takes, layers the people (original pixels, no generated faces), sums the original audio tracks with one common gain, and keeps every clean track as ground truth. Only the composite clip is sent to inference.'),
        h('div', { class: 'toolbar' },
          h('div', { class: 'field' }, h('label', null, 'Takes (2–6 videos)'), files),
          h('div', { class: 'field' }, h('label', null, 'Name'), name),
          h('div', { class: 'field' }, h('label', null, 'Levels'), levels),
          h('div', { class: 'field' }, h('label', null, 'Extra gain dB'), gains),
          h('div', { class: 'field' }, h('label', null, 'Noise'), noise),
          h('div', { class: 'field' }, h('label', null, 'SNR dB'), snr), go, status)));
  }

  function card(x: any): HTMLElement {
    const r = x.results;
    const status = h('span', { class: 'mono note' }, '');
    const busy = (x.jobs || []).find((j: any) => ['queued', 'running'].includes(j.status));
    const btns = h('div', { class: 'btn-row' },
      x.session ? h('a', { class: 'btn small', href: `#/lab?session=${x.session}` }, 'OPEN IN VIDEO LAB ▶') : null,
      !x.session ? h('button', { class: 'btn small primary', onclick: () => void runJob(api.processExperiment(x.id), 'processing', status) }, 'PROCESS WITH PHANTOM') : null,
      x.session ? h('button', { class: 'btn small', onclick: () => void runJob(api.evaluateExperiment(x.id), 'evaluating', status) }, r ? 'RE-EVALUATE' : 'EVALUATE') : null,
      r ? h('button', { class: 'btn small', onclick: () => void runJob(api.experimentProduction(x.id), 'exporting', status) }, 'EXPORT ASSETS') : null,
      status);
    if (busy) status.textContent = `${busy.kind} ${Math.round(busy.progress * 100)}%`;
    const head = h('div', { class: 'panel-head' }, h('h2', null, x.name),
      h('span', { class: 'badge composite', title: x.classification }, 'controlled composite'));
    const body = h('div', { class: 'panel-body grid' },
      h('div', { class: 'notice' }, h('b', null, 'Controlled test'), h('span', null, x.classification)), btns);
    if (!r) {
      body.append(h('div', { class: 'mono note' }, `${x.sources.length} takes · ${fmt.time(x.output.seconds)} · ${x.output.resolution.join('×')} @ ${x.output.fps} fps · status ${x.status}`));
      return h('div', { class: 'panel' }, head, body);
    }
    const ident = r.identity || {};
    const sim = ident.clean_reference_similarity as number[][] | null;
    const off = sim ? sim.flatMap((row, i) => row.filter((_, j) => j !== i)) : [];
    const perf = r.performance || {};
    body.append(h('div', { class: 'metrics' },
      met('PHANTOM · mean SI-SDRi', `${fmt.db(r.mean_si_sdri)} dB`, `Falcon per face · ${r.rows.length} speakers`, 'lime'),
      met('Audio-only baseline', r.baseline?.available ? `${fmt.db(r.baseline.mean_si_sdri)} dB` : '—', 'TIGER-tiny, ORACLE output pick', 'violet'),
      met('Same voice?', off.length ? `${Math.min(...off).toFixed(2)}–${Math.max(...off).toFixed(2)}` : '—', 'WeSpeaker cosine between the CLEAN takes', ''),
      met('Visual identities', `${ident.tracks ?? '—'} tracks`, `merges ${(ident.tracking_merges || []).length} · re-acquisitions ${(ident.reacquisitions || []).reduce((a: number, b: number) => a + b, 0)}`, ''),
      met('Upload → ready', perf.wall_seconds_upload_to_ready != null ? `${perf.wall_seconds_upload_to_ready.toFixed(1)} s` : '—', `${fmt.time(perf.clip_seconds)} clip · peak RSS ${perf.server_rss_mb_peak ?? '—'} MB`, '')));
    const tbl = h('table', { class: 'tbl' }, h('tr', null, ...['Track', 'Take', 'SI-SDR', 'Mixture', 'SI-SDRi', 'Leakage (dB)', 'Artefacts', 'Speech kept', 'Lag', 'Sync vs take', 'TIGER oracle'].map((c) => h('th', null, c))),
      ...r.rows.map((w: any) => {
        const sy = r.sync?.composite_vs_original_take?.[w.name];
        const tg = r.baseline?.rows?.find((b: any) => b.source === w.source);
        return h('tr', null, h('td', null, h('b', { style: `border-left:8px solid ${COLORS[(w.speaker - 1) % 6]};padding-left:6px` }, w.name)),
          h('td', null, `${w.source} · ${w.source_file}`), h('td', { class: 'num' }, fmt.db(w.si_sdr)), h('td', { class: 'num' }, fmt.db(w.si_sdr_mixture)),
          h('td', { class: 'num', style: 'font-weight:700' }, fmt.db(w.si_sdri)),
          h('td', null, Object.entries(w.leakage_db).map(([k, v]) => `${k.replace('source_', 'take ')}: ${v}`).join(' · ')),
          h('td', { class: 'num' }, w.artifact_db), h('td', { class: 'num' }, w.preservation?.preserved_fraction != null ? fmt.pct(w.preservation.preserved_fraction) : '—'),
          h('td', { class: 'num' }, `${w.lag_ms} ms`), h('td', { class: 'num' }, sy ? `Δ ${sy.delta_ms} ms` : '—'),
          h('td', { class: 'num' }, tg ? fmt.db(tg.si_sdri) : '—'));
      }));
    body.append(h('div', { class: 'scroll-x' }, tbl),
      h('div', { class: 'note mono' }, `Mapping by face position: ${Object.entries(r.mapping.visual).map(([k, v]) => `${k} → ${v}`).join(' · ')} · audio-optimal mapping ${r.mapping.agree ? 'agrees' : 'DISAGREES'}. `,
        `Identity engine: ${Object.entries(ident.state_counts || {}).map(([k, v]) => `${k} ${v}`).join(' · ')}; segments where another voiceprint scored higher: ${ident.segments_where_another_voiceprint_scored_higher ?? '—'}.`));
    // A/B listening
    const spSel = h('select', { class: 'input' }, ...r.rows.map((w: any) => h('option', { value: String(w.speaker) }, `${w.name} (take ${w.source})`))) as HTMLSelectElement;
    const variants = h('div', { class: 'ab' });
    const play = h('button', { class: 'btn primary' }, 'PLAY');
    const abStatus = h('span', { class: 'mono note' }, '');
    play.onclick = () => { if (!ab) return; if (ab.isPlaying()) ab.pause(); else void ab.play(); play.textContent = ab.isPlaying() ? 'PAUSE' : 'PLAY'; };
    async function loadAB() {
      ab?.dispose(); ab = new RealityMixer(); play.textContent = 'PLAY';
      const w = r.rows.find((q: any) => String(q.speaker) === spSel.value);
      const tag = `speaker_${String(w.speaker).padStart(2, '0')}`;
      const tg = r.baseline?.rows?.find((b: any) => b.source === w.source);
      const opts: [string, string][] = [
        ['Mixture (all three)', api.experimentAudio(x.id, `${tag}_1_mixture.wav`)],
        [`PHANTOM · ${w.name}`, api.experimentAudio(x.id, `${tag}_2_phantom.wav`)],
        [`Ground truth · take ${w.source} alone`, api.experimentAudio(x.id, `${tag}_3_ground_truth.wav`)],
        ['What PHANTOM got wrong (leakage + artefacts)', api.experimentAudio(x.id, `${tag}_4_error_leakage_plus_artifacts.wav`)],
      ];
      if (tg) opts.push([`TIGER audio-only (oracle pick, out ${tg.tiger_output})`, api.experimentAudio(x.id, `baseline_tiger/tiger_out${tg.tiger_output}.wav`)]);
      clear(variants); abStatus.textContent = 'loading…';
      try {
        const bufs = await Promise.all(opts.map(([, u]) => ab!.decode(u)));
        if (disposed) return;
        ab.setOriginal(bufs[0], null);
        opts.forEach((_, i) => ab!.addChannel(String(i), bufs[i], null));
        ab.soloOnly('1');
        const bs = opts.map(([label], i) => h('button', { class: `btn small ${i === 1 ? 'on' : ''}`, onclick: () => { ab!.soloOnly(String(i)); bs.forEach((b, j) => b.classList.toggle('on', j === i)); } }, label));
        variants.append(...bs, h('div', { class: 'note', style: 'width:100%' },
          `SI-SDR ${fmt.db(w.si_sdr_mixture)} → ${fmt.db(w.si_sdr)} dB · leakage ${Object.values(w.leakage_db).join(' / ')} dB · all variants loudness-matched for fair listening`));
        abStatus.textContent = '';
      } catch (e) { abStatus.textContent = `could not load: ${(e as Error).message}`; }
    }
    spSel.onchange = () => void loadAB();
    body.append(h('div', { class: 'toolbar' }, h('div', { class: 'field' }, h('label', null, 'A/B · track'), spSel), play, abStatus), variants);
    void loadAB();
    return h('div', { class: 'panel' }, head, body);
  }

  async function render() {
    const data = await api.experiments().catch(() => ({ experiments: [] as any[] }));
    if (disposed) return;
    ab?.dispose(); ab = null;
    clear(el);
    el.append(h('div', { class: 'section-title mono' }, 'CONTROLLED EXPERIMENTS · recorded takes, layered and summed · exact references · not live'));
    data.experiments.forEach((x) => el.append(card(x)));
    el.append(generator());
  }
  void render();
  return { el, dispose() { disposed = true; ab?.dispose(); } };
}

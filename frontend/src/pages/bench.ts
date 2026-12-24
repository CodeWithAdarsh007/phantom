import { api } from '../services/api';
import { h, clear, fmt, download, toast, speakerColor } from '../services/dom';
import { RealityMixer } from '../audio/mixer';
import type { Page } from './videolab';
import { experimentsPanel } from './experiments';

export function benchArena(): Page {
  const root = h('div', { class: 'page' });
  let ab: RealityMixer | null = null;
  let disposed = false;
  root.append(h('div', { class: 'page-title' }, h('h1', null, 'Benchmark Arena'),
    h('span', { class: 'sub' }, 'identical inputs, exact references where they exist · SYNTHETIC mixtures are labelled · listening verdicts are yours')));
  const exp = experimentsPanel();
  const body = h('div', { class: 'stack' });
  root.append(exp.el, body);

  async function render() {
    const data = await api.benchmarks().catch(() => ({}));
    if (disposed) return;
    clear(body);
    const sc = (data as any).scenarios as Record<string, any> | undefined;
    if (!sc || !Object.keys(sc).length) {
      body.append(h('div', { class: 'empty' }, h('h3', null, 'No benchmark results yet'), h('div', { class: 'mono' }, 'Run ./scripts/benchmark.sh to generate the synthetic scenarios and measure them.')));
      return;
    }
    const list = Object.values(sc) as any[];
    const rows = list.flatMap((s) => s.rows.map((r: any) => ({ ...r, scenario: s.scenario, title: s.title })));
    const three = list.find((s) => s.scenario === 'S03_three_speakers');
    const baselines = (data as any).baselines?.scenarios || {};
    body.append(h('div', { class: 'metrics' },
      met('Scenarios measured', String(list.length), 'SYNTHETIC (GRID faces + exact references)', 'violet'),
      met('3 speakers · mean SI-SDRi', three ? `${fmt.db(three.mean_si_sdri)} dB` : '—', 'Falcon per face vs. raw mixture', 'lime'),
      met('Best speaker result', `${fmt.db(Math.max(...rows.map((r: any) => r.si_sdri ?? -99)))} dB`, 'SI-SDR improvement', ''),
      met('Worst speaker result', `${fmt.db(Math.min(...rows.map((r: any) => r.si_sdri ?? 99)))} dB`, 'see failure cases below', ''),
      met('Identity association', `${list.filter((s) => s.association_unique).length}/${list.length}`, 'scenarios with one face ↔ one source', '')));

    // ---- bars
    const maxV = Math.max(15, ...rows.map((r: any) => r.si_sdri ?? 0));
    const bars = h('div', { class: 'bars' });
    for (const r of rows) {
      const v = r.si_sdri ?? 0;
      const tg = baselines[r.scenario]?.rows?.find((x: any) => x.source === r.source);
      bars.append(h('div', { class: 'bar-row' },
        h('span', { class: 'lbl2', title: r.title }, `${r.scenario.replace(/^S\d+_/, '')} · #${r.speaker}`),
        h('div', { class: 'track', title: tg ? `TIGER oracle ${fmt.db(tg.si_sdri)} dB` : '' },
          h('i', { style: `width:${Math.max(0, (v / maxV) * 100)}%;background:${speakerColor(r.speaker)}` }),
          tg ? h('b', { style: `position:absolute;top:-2px;bottom:-2px;left:${Math.max(0, (tg.si_sdri / maxV) * 100)}%;width:4px;background:#181818` }) : null),
        h('span', { class: 'num' }, `${fmt.db(v)} dB`)));
    }
    body.append(h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'SI-SDR improvement per extracted speaker'),
      h('span', { class: 'tag' }, 'bar = Falcon (PHANTOM) · black tick = TIGER-tiny audio-only with ORACLE output assignment')),
      h('div', { class: 'panel-body' }, bars)));

    // ---- A/B
    const scSel = h('select', { class: 'input' }, ...list.map((s) => h('option', { value: s.scenario }, `${s.scenario} · ${s.title}`))) as HTMLSelectElement;
    const spSel = h('select', { class: 'input' }) as HTMLSelectElement;
    const variants = h('div', { class: 'ab' });
    const play = h('button', { class: 'btn primary' }, 'PLAY');
    const status = h('span', { class: 'mono note' }, '');
    const abPanel = h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'A/B listening'), h('span', { class: 'tag' }, 'sample-synchronised switching · headphones')),
      h('div', { class: 'panel-body grid' }, h('div', { class: 'toolbar' }, h('div', { class: 'field' }, h('label', null, 'Scenario'), scSel), h('div', { class: 'field' }, h('label', null, 'Target speaker'), spSel), play, status), variants));
    body.append(abPanel);
    const fillSp = () => {
      const s = sc[scSel.value];
      clear(spSel);
      s.rows.forEach((r: any) => spSel.append(h('option', { value: String(r.speaker) }, `#${r.speaker} → source ${r.source} (${r.grid_speaker})`)));
      void loadAB();
    };
    scSel.onchange = fillSp; spSel.onchange = () => void loadAB();
    play.onclick = () => { if (!ab) return; if (ab.isPlaying()) ab.pause(); else void ab.play(); play.textContent = ab.isPlaying() ? 'PAUSE' : 'PLAY'; };
    async function loadAB() {
      ab?.dispose(); ab = new RealityMixer();
      const s = sc![scSel.value];
      const r = s.rows.find((x: any) => String(x.speaker) === spSel.value);
      clear(variants); status.textContent = 'loading…';
      const pad = (n: number) => String(n).padStart(2, '0');
      const opts: [string, string][] = [
        ['Mixture (what the mic heard)', `/api/benchmarks/audio/${s.scenario}/mixture.wav`],
        [`PHANTOM / Falcon #${r.speaker}`, api.file(s.session, `audio/speaker_${pad(r.speaker)}.wav`)],
      ];
      if (r.si_sdr_enhanced != null) opts.push(['Falcon + DeepFilterNet3', api.file(s.session, `audio/enhanced/speaker_${pad(r.speaker)}.wav`)]);
      const tg = baselines[s.scenario]?.rows?.find((x: any) => x.source === r.source);
      if (tg?.file) opts.push(['TIGER-tiny audio-only (oracle pick)', `/api/benchmarks/artifact/${tg.file}`]);
      opts.push(['Clean reference (ground truth)', `/api/benchmarks/audio/${s.scenario}/sources/source_${pad(r.source)}_${r.grid_speaker}.wav`]);
      try {
        const bufs = await Promise.all(opts.map(([, u]) => ab!.decode(u)));
        if (disposed) return;
        ab.setOriginal(bufs[0], null);
        opts.forEach(([, ], i) => ab!.addChannel(String(i), bufs[i], null));
        ab.soloOnly('1');
        const btns = opts.map(([label], i) => h('button', { class: `btn small ${i === 1 ? 'on' : ''}`, onclick: () => {
          ab!.soloOnly(String(i)); btns.forEach((b, j) => b.classList.toggle('on', j === i));
        } }, label));
        variants.append(...btns, h('div', { class: 'note', style: 'width:100%' },
          `SI-SDR: mixture ${fmt.db(r.si_sdr_mixture)} dB → Falcon ${fmt.db(r.si_sdr)} dB${r.si_sdr_enhanced != null ? ` → +DFN3 ${fmt.db(r.si_sdr_enhanced)} dB` : ''}${tg ? ` · TIGER (oracle) ${fmt.db(tg.si_sdr)} dB` : ''} · leakage from others ${(r.leakage_db || []).map((v: number) => v + ' dB').join(', ')}`));
        status.textContent = '';
      } catch (e) {
        status.textContent = 'Audio not on this machine. The numbers above ship with the repo; the benchmark audio does not (licences). '
          + 'To listen: python scripts/fetch_benchmark_sources.py, then python scripts/benchmark.py quick.';
        console.info('A/B audio unavailable:', (e as Error).message);
      }
    }
    fillSp();

    // ---- full table
    const tbl = h('table', { class: 'tbl' }, h('tr', null, ...['Scenario', 'Tests', '#', 'Src', 'Face visible', 'SI-SDR', 'Mixture', 'SI-SDRi', '+DFN3', 'Leakage (dB)', 'Artefacts', 'RTF'].map((x) => h('th', null, x))),
      ...list.flatMap((s) => s.rows.map((r: any, i: number) => h('tr', null,
        h('td', null, i === 0 ? h('span', null, s.scenario, h('div', { class: 'note' }, s.title)) : ''), h('td', null, i === 0 ? (s.tests || []).join(' ') : ''),
        h('td', { class: 'num' }, r.speaker), h('td', null, `${r.source} ${r.grid_speaker}`), h('td', { class: 'num' }, fmt.pct(r.visible_fraction)),
        h('td', { class: 'num' }, fmt.db(r.si_sdr)), h('td', { class: 'num' }, fmt.db(r.si_sdr_mixture)), h('td', { class: 'num', style: 'font-weight:700' }, fmt.db(r.si_sdri)),
        h('td', { class: 'num' }, r.si_sdr_enhanced != null ? fmt.db(r.si_sdr_enhanced) : '—'), h('td', null, (r.leakage_db || []).join(' / ')),
        h('td', { class: 'num' }, r.artifact_db ?? '—'), h('td', { class: 'num' }, s.rtf_per_speaker?.[r.speaker - 1]?.toFixed(3) ?? '—')))));
    body.append(h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'All measurements'),
      h('div', { class: 'btn-row' }, h('button', { class: 'btn small', onclick: () => download('/api/benchmarks/export.csv', 'phantom_benchmarks.csv') }, '↓ CSV'),
        h('button', { class: 'btn small', onclick: () => { const b = new Blob([JSON.stringify(data, null, 1)], { type: 'application/json' }); download(URL.createObjectURL(b), 'phantom_benchmarks.json'); } }, '↓ JSON'))),
      h('div', { class: 'panel-body scroll-x' }, tbl)));

    // ---- extra studies
    const extra = h('div', { class: 'cols-2' });
    const hw = (data as any).hardware;
    if (hw) extra.append(h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'Hardware (this computer)'), h('span', { class: 'tag' }, hw.machine || '')),
      h('div', { class: 'panel-body scroll-x' }, h('table', { class: 'tbl' }, h('tr', null, ...['Measurement', 'Value', 'Notes'].map((x) => h('th', null, x))),
        ...(hw.rows || []).map((r: any) => h('tr', null, h('td', null, r.name), h('td', { class: 'num' }, r.value), h('td', null, r.note || '')))))));
    const st = (data as any).sync_tolerance;
    if (st) extra.append(h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'A/V offset tolerance'), h('span', { class: 'tag' }, st.scenario)),
      h('div', { class: 'panel-body' }, h('div', { class: 'bars' }, ...st.rows.map((r: any) => h('div', { class: 'bar-row' }, h('span', null, `${r.offset_ms > 0 ? '+' : ''}${r.offset_ms} ms`),
        h('div', { class: 'track' }, h('i', { style: `width:${Math.max(0, (r.mean_si_sdri / 12) * 100)}%;background:${r.offset_ms === 0 ? '#D7FF38' : '#76B8FF'}` })), h('span', { class: 'num' }, `${fmt.db(r.mean_si_sdri)} dB`)))),
        h('div', { class: 'note' }, st.note || ''))));
    const abl = (data as any).ablation;
    if (abl) extra.append(h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'Ablation: what does each part add?'), h('span', { class: 'tag' }, abl.scenario)),
      h('div', { class: 'panel-body scroll-x' }, h('table', { class: 'tbl' }, h('tr', null, ...['Configuration', 'Mean SI-SDRi', 'Notes'].map((x) => h('th', null, x))),
        ...abl.rows.map((r: any) => h('tr', null, h('td', null, r.config), h('td', { class: 'num' }, fmt.db(r.mean_si_sdri)), h('td', null, r.note || '')))))));
    const lock = (data as any).lock;
    if (lock) extra.append(h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'PHANTOM LOCK feasibility'), h('span', { class: 'tag' }, lock.status)),
      h('div', { class: 'panel-body' }, h('p', { class: 'mono' }, lock.summary), h('ul', { class: 'mono note' }, ...(lock.findings || []).map((f: string) => h('li', null, f))))));
    if (extra.childElementCount) body.append(extra);

    // ---- failure cases
    const worst = [...rows].sort((a: any, b: any) => (a.si_sdri ?? 0) - (b.si_sdri ?? 0)).slice(0, 4);
    body.append(h('div', { class: 'panel' }, h('div', { class: 'panel-head' }, h('h2', null, 'Failure cases (lowest SI-SDRi)'), h('span', { class: 'tag' }, 'measured, not cherry-picked')),
      h('div', { class: 'panel-body scroll-x' }, h('table', { class: 'tbl' }, h('tr', null, ...['Scenario', 'Speaker', 'SI-SDRi', 'Leakage', 'Face visible', 'Likely cause'].map((x) => h('th', null, x))),
        ...worst.map((r: any) => h('tr', null, h('td', null, r.scenario), h('td', null, `#${r.speaker} (${r.grid_speaker})`), h('td', { class: 'num' }, fmt.db(r.si_sdri)),
          h('td', null, (r.leakage_db || []).join(' / ')), h('td', { class: 'num' }, fmt.pct(r.visible_fraction)), h('td', null, cause(r))))))));
    body.append(h('div', { class: 'notice warn' }, h('b', null, 'Pending'), h('span', null, 'English/Hindi/Hinglish recordings of real people (T04–T06), real head turns, real live capture: these need your recordings. Synthetic results above use GRID English command sentences.')));
  }

  function cause(r: any): string {
    const leak = Math.max(...(r.leakage_db || [-99]));
    if (r.visible_fraction < 0.8) return 'face not visible for part of the clip (crop held)';
    if (leak > -8) return 'strong leakage from a similar voice';
    if ((r.artifact_db ?? -99) > -3) return 'heavy processing artefacts';
    if (r.noise_db != null && r.noise_db > -6) return 'residual noise';
    return 'low-resolution face (GRID ~100 px)';
  }
  function met(k: string, v: string, n: string, cls: string) {
    return h('div', { class: `metric ${cls}` }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v), h('div', { class: 'n' }, n));
  }
  void render().catch((e) => toast(String(e), 'err'));
  return { el: root, dispose() { disposed = true; ab?.dispose(); exp.dispose(); } };
}

import { api } from '../services/api';
import { h, clear, toast, fmt } from '../services/dom';
import { prefs } from '../services/state';
import type { Page } from './videolab';

export function settingsPage(): Page {
  const root = h('div', { class: 'page' });
  root.append(h('div', { class: 'page-title' }, h('h1', null, 'Settings'), h('span', { class: 'sub' }, 'only options that change something')));
  const body = h('div', { class: 'cols-2' });
  root.append(body);

  async function render() {
    clear(body);
    const [health, st, dev, list, reg] = await Promise.all([
      api.health().catch(() => ({ ok: false })), api.status().catch(() => ({})), api.devices().catch(() => ({ devices: [] })),
      api.sessions().catch(() => ({ sessions: [] })), api.registry().catch(() => ({ install_footprint: {} })),
    ]);
    const device = h('div', { class: 'seg' }, ...['auto', 'cuda', 'mps', 'cpu'].map((d) =>
      h('button', { class: prefs.device() === d ? 'on' : '', onclick: () => { prefs.setDevice(d); render(); toast(`New sessions will use ${d.toUpperCase()}.`); } }, d)));
    const mode = h('div', { class: 'seg' }, ...['ECO', 'BALANCED', 'MAX'].map((d) =>
      h('button', { class: prefs.mode() === d ? 'on' : '', onclick: () => { prefs.setMode(d); render(); } }, d)));
    const fp = (reg as any).install_footprint || {};
    body.append(
      h('div', { class: 'stack' },
        h('div', { class: 'panel' },
          h('div', { class: 'panel-head' }, h('h2', null, 'Compute')),
          h('div', { class: 'panel-body grid' },
            h('div', { class: 'field' }, h('label', null, 'Falcon device for new sessions'), device,
              h('div', { class: 'note' }, `MPS available: ${(st as any).mps_available ? 'yes' : 'no'} · CUDA available: ${(st as any).cuda_available ? 'yes' : 'no'} · AUTO falls back to CPU if the GPU warm-up fails.`)),
            h('div', { class: 'field' }, h('label', null, 'Default live performance mode'), mode,
              h('div', { class: 'note' }, 'ECO = 1 extracted speaker per hop, BALANCED = 2, MAX = 3. Each speaker costs one Falcon window every 0.5 s.')))),
        h('div', { class: 'panel' },
          h('div', { class: 'panel-head' }, h('h2', null, 'Health')),
          h('div', { class: 'panel-body grid' },
            h('div', { class: `notice ${(health as any).ok ? 'info' : 'err'}` }, h('b', null, (health as any).ok ? 'Ready' : 'Problem'),
              h('span', { class: 'mono' }, Object.entries((health as any).models || {}).map(([k, v]: any) => `${k}:${v.installed ? 'ok' : 'MISSING'}`).join(' · '))),
            h('div', { class: 'btn-row' },
              h('button', { class: 'btn', onclick: async (e: Event) => {
                const b = e.target as HTMLButtonElement; b.disabled = true; b.textContent = 'RUNNING…';
                const r = await api.health(true).catch((x) => ({ error: String(x) }));
                b.disabled = false; b.textContent = 'Run real model smoke test';
                toast((r as any).falcon_smoke?.ok ? `Falcon OK on ${(r as any).falcon_smoke.device}: ${(r as any).falcon_smoke.window_ms} ms per 2 s window` : `Smoke test failed: ${JSON.stringify(r).slice(0, 200)}`, (r as any).falcon_smoke?.ok ? 'ok' : 'err', 8000);
              } }, 'Run real model smoke test')),
            h('div', { class: 'note' }, `Server bound to ${(st as any).network_binding}:${(st as any).port} · telemetry: ${(st as any).telemetry} · Hugging Face offline mode on`)))),
      h('div', { class: 'stack' },
        h('div', { class: 'panel' },
          h('div', { class: 'panel-head' }, h('h2', null, 'Privacy & data'), h('span', { class: 'tag' }, `data folder ${fmt.mb(fp.data_dir_bytes, 0)} MB`)),
          h('div', { class: 'panel-body grid' },
            h('div', { class: 'notice' }, h('span', null, 'Recordings, voiceprints, mouth crops and transcripts are stored only in ', h('span', { class: 'mono' }, 'project-phantom/data/'), '. Voiceprints are session-local and never compared with anything outside the session. Nothing is uploaded.')),
            h('table', { class: 'tbl' },
              h('tr', null, h('th', null, 'Session'), h('th', null, 'Status'), h('th', null, 'Delete')),
              ...(list as any).sessions.map((s: any) => h('tr', null,
                h('td', null, s.name, h('div', { class: 'note' }, s.id)), h('td', null, s.status),
                h('td', null, h('div', { class: 'btn-row' },
                  h('button', { class: 'btn small', title: 'voiceprints (biometric)', onclick: () => del(s.id, 'embeddings') }, 'voiceprints'),
                  h('button', { class: 'btn small', onclick: () => del(s.id, 'transcripts') }, 'transcripts'),
                  h('button', { class: 'btn small', onclick: () => del(s.id, 'crops') }, 'mouth crops'),
                  h('button', { class: 'btn small danger', onclick: async () => { if (confirm(`Delete session "${s.name}" and all its files?`)) { await api.remove(s.id); toast('Session deleted.', 'ok'); render(); } } }, 'everything')))))),
            h('button', { class: 'btn', onclick: () => { prefs.clear(); toast('Browser preferences cleared.'); } }, 'Clear browser preferences'))),
        h('div', { class: 'panel' },
          h('div', { class: 'panel-head' }, h('h2', null, 'Audio routing (virtual microphone)')),
          h('div', { class: 'panel-body grid' },
            h('div', { class: `notice ${(dev as any).blackhole_installed ? 'info' : 'warn'}` }, h('b', null, (dev as any).blackhole_installed ? 'BlackHole found' : 'No virtual audio device'),
              h('span', null, (dev as any).blackhole_installed ? 'Choose BlackHole as the output device in Live Studio, then BlackHole as the microphone in Zoom/Meet/Discord/OBS.' :
                'PHANTOM will not install drivers. To route PHANTOM into Zoom/Meet/OBS, install BlackHole 2ch yourself (brew install --cask blackhole-2ch, needs admin + restart), then pick it as Live Studio output.')),
            h('table', { class: 'tbl' }, h('tr', null, h('th', null, 'Audio device (server view)'), h('th', null, 'in'), h('th', null, 'out')),
              ...((dev as any).devices || []).map((d: any) => h('tr', null, h('td', null, d.name), h('td', { class: 'num' }, d.inputs), h('td', { class: 'num' }, d.outputs)))),
            h('div', { class: 'note' }, 'PHANTOM processes what the microphone captured. It does not cancel sound reaching anyone\'s ears and is not a hearing aid. Use headphones to avoid feedback.')))),
    );
  }
  async function del(id: string, what: string) {
    const r = await api.removeDerived(id, what).catch((e) => ({ error: e.message }));
    toast((r as any).error ? `Failed: ${(r as any).error}` : `Deleted: ${((r as any).removed || []).join(', ') || 'nothing to delete'}`, (r as any).error ? 'err' : 'ok');
  }
  void render();
  return { el: root, dispose() { /* nothing */ } };
}

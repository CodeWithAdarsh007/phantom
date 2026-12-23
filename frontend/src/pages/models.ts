import { api } from '../services/api';
import { h, clear, fmt } from '../services/dom';
import type { Page } from './videolab';

const ACCENT: Record<string, string> = { falcon: '#D7FF38', face_landmarker: '#76B8FF', yunet: '#76B8FF', wespeaker: '#C3AEFF', deepfilternet3: '#FF9F5A', tiger_tiny: '#EAECE7' };

export function modelStack(): Page {
  const root = h('div', { class: 'page' });
  let timer = 0;
  root.append(h('div', { class: 'page-title' }, h('h1', null, 'Model Stack'),
    h('span', { class: 'sub' }, 'every number below is measured from the files on disk or from this process — nothing typed in by hand')));
  const body = h('div');
  root.append(body);

  async function render() {
    let reg: Record<string, any>, st: Record<string, any>;
    try { [reg, st] = await Promise.all([api.registry(), api.status()]); }
    catch (e) { clear(body); body.append(h('div', { class: 'notice err' }, (e as Error).message)); return; }
    clear(body);
    const models = reg.models as any[];
    const core = models.filter((m) => m.required && m.installed);
    const fp = reg.install_footprint || {};
    body.append(
      h('div', { class: 'models-hero' },
        h('div', { class: 'total-card' },
          h('div', { class: 'big' }, fmt.mb(reg.core_weight_bytes, 1), h('small', null, 'MB')),
          h('div', { class: 'cap' }, `Core extraction stack · ${core.length} models`),
          h('div', { class: 'note', style: 'color:#a9aba4' }, core.map((m) => `${m.name} ${fmt.mb(m.size_bytes, 2)} MB`).join(' + ')),
          h('div', { class: 'cap', style: 'margin-top:14px;color:var(--lime)' }, `${fmt.mb(reg.all_weight_bytes, 1)} MB with every optional model`),
        ),
        h('div', { class: 'metrics', style: 'align-content:start' },
          m('Backend RAM now', `${Math.round(st.rss_mb)} MB`, 'resident set of the PHANTOM server process'),
          m('System memory used', `${st.system_memory_percent}%`, `${st.system_memory_available_mb} MB available`),
          m('Model files on disk', `${fmt.mb(fp.models_dir_bytes, 0)} MB`, 'models/ folder (weights + deep-filter binary)'),
          m('Python environment', fp.venv_bytes ? `${fmt.mb(fp.venv_bytes, 0)} MB` : '—', 'PyTorch, MediaPipe, OpenCV, ONNX Runtime…'),
          m('Frontend build', fp.frontend_dist_bytes ? `${fmt.mb(fp.frontend_dist_bytes, 1)} MB` : '—', 'incl. local fonts'),
          m('Session data', fp.data_dir_bytes != null ? `${fmt.mb(fp.data_dir_bytes, 0)} MB` : '—', 'recordings + derived files (deletable)'),
        )),
      h('div', { class: 'model-cards' }, ...models.map(card)),
      h('p', { class: 'note' }, 'Weight size = bytes of the checkpoint file(s). DeepFilterNet3 is shipped inside its executable, so its size includes the program. Runtime memory is the process RSS, which also includes PyTorch itself. Latency figures come from artifacts/benchmarks/hardware.json (scripts/benchmark.sh).'),
    );
  }

  function card(mo: any) {
    const meas = mo.measured || {};
    const size = mo.size_bytes;
    const big = size == null ? '—' : size >= 1e6 ? fmt.mb(size, size >= 1e7 ? 1 : 2) : (size / 1e3).toFixed(0);
    const unit = size == null ? '' : size >= 1e6 ? 'MB' : 'KB';
    return h('div', { class: `mcard ${mo.required ? 'req' : ''}` },
      h('div', { class: 'mhead' },
        h('div', null, h('div', { class: 'mname' }, mo.name), h('div', { class: 'note' }, mo.version)),
        h('div', { style: 'display:flex;flex-direction:column;gap:4px;align-items:flex-end' },
          h('span', { class: `badge ${mo.required ? 'lime' : ''}` }, mo.required ? 'required' : 'optional'),
          h('span', { class: `badge ${mo.loaded ? 'black' : ''}` }, mo.installed ? (mo.loaded ? `loaded · ${mo.loaded_devices.join(',')}` : 'not loaded') : 'NOT INSTALLED'))),
      h('div', { class: 'msize' }, big, h('small', null, ` ${unit}`)),
      h('div', { class: 'mparams' }, mo.params_total ? `${fmt.int(mo.params_total)} parameters` : 'parameters: not verified',
        mo.params_trainable && mo.params_trainable !== mo.params_total ? ` · ${fmt.int(mo.params_trainable)} trained (audio net)` : ''),
      h('div', { class: 'mrole' }, mo.role),
      h('dl', null,
        h('dt', null, 'licence'), h('dd', null, mo.license),
        h('dt', null, 'revision'), h('dd', null, String(mo.revision).slice(0, 16)),
        h('dt', null, 'devices'), h('dd', null, (mo.devices || []).join(', ')),
        h('dt', null, 'latency'), h('dd', null, meas.latency ? meas.latency : 'not yet measured'),
        h('dt', null, 'memory'), h('dd', null, meas.memory ? meas.memory : '—'),
        h('dt', null, 'sha-256'), h('dd', null, Object.values(mo.sha256 || {}).map((s) => String(s).slice(0, 16) + '…').join(' ') || '—'),
        h('dt', null, 'limits'), h('dd', null, (mo.limitations || []).join(' ')),
      ),
      h('div', { class: 'mstrip', style: `background:${ACCENT[mo.id] || '#EAECE7'}` }));
  }
  function m(k: string, v: string, n: string) {
    return h('div', { class: 'metric' }, h('div', { class: 'k' }, k), h('div', { class: 'v' }, v), h('div', { class: 'n' }, n));
  }
  void render();
  timer = window.setInterval(render, 10000) as unknown as number;
  return { el: root, dispose() { clearInterval(timer); } };
}

import '@fontsource/poppins/400.css';
import '@fontsource/poppins/600.css';
import '@fontsource/poppins/700.css';
import '@fontsource/poppins/800.css';
import '@fontsource/poppins/900.css';
import '@fontsource/ibm-plex-mono/400.css';
import '@fontsource/ibm-plex-mono/500.css';
import '@fontsource/ibm-plex-mono/600.css';
import '@fontsource/ibm-plex-mono/700.css';
import './styles/tokens.css';
import './styles/components.css';
import './styles/pages.css';

import { h, clear } from './services/dom';
import { api } from './services/api';
import { videoLab, type Page } from './pages/videolab';
import { liveStudio } from './pages/live';
import { signalLab } from './pages/signal';
import { modelStack } from './pages/models';
import { benchArena } from './pages/bench';
import { transcriptsPage } from './pages/transcripts';
import { settingsPage } from './pages/settings';
import { productionMode } from './pages/production';
import { fusionStudio } from './pages/fusion';

const ROUTES: { path: string; label: string; make: (p: URLSearchParams) => Page }[] = [
  { path: 'lab', label: 'Video Lab', make: videoLab },
  { path: 'live', label: 'Live Studio', make: liveStudio },
  { path: 'fusion', label: 'Fusion Studio', make: fusionStudio },
  { path: 'signal', label: 'Signal Lab', make: signalLab },
  { path: 'models', label: 'Model Stack', make: modelStack },
  { path: 'bench', label: 'Benchmark Arena', make: benchArena },
  { path: 'transcripts', label: 'Transcripts', make: transcriptsPage },
  { path: 'settings', label: 'Settings', make: settingsPage },
];

const app = document.getElementById('app')!;
let current: Page | null = null;

const statusDevice = h('div', { class: 'v' }, '—');
const statusMem = h('div', { class: 'v' }, '—');
const statusModels = h('div', { class: 'v' }, '—');
const statusCam = h('div', { class: 'v' }, 'OFF');
const camCell = h('div', { class: 'status-cell', title: 'Camera and microphone are only used in Live Studio, while it runs' }, h('div', { class: 'k' }, 'Cam / Mic'), statusCam);
const header = h('header', { class: 'header' },
  h('div', { class: 'brand' },
    h('div', { class: 'brand-mark' }, h('span', { class: 'ep' }, 'TECH SIDE QUEST / EP.005'), h('span', { class: 'name' }, 'PHANTOM.')),
    h('div', { class: 'brand-tag' }, 'Control what you hear.', h('small', null, 'local multi-model voice console · nothing leaves this computer'))),
  h('div'),
  h('div', { class: 'header-status' },
    h('div', { class: 'status-cell ok' }, h('div', { class: 'k' }, 'Processing'), h('div', { class: 'v' }, 'LOCAL')),
    h('div', { class: 'status-cell' }, h('div', { class: 'k' }, 'Inference device'), statusDevice),
    h('div', { class: 'status-cell' }, h('div', { class: 'k' }, 'Model weights'), statusModels),
    h('div', { class: 'status-cell' }, h('div', { class: 'k' }, 'Backend RAM'), statusMem),
    camCell));
const nav = h('nav', { class: 'nav' }, ...ROUTES.map((r) => h('a', { href: `#/${r.path}`, dataset: { path: r.path } }, r.label)),
  h('span', { class: 'spacer' }), h('a', { href: '#/production', class: 'nav-prod', dataset: { path: 'production' } }, 'Production ▶'));
const main = h('main');
const shell = h('div', { class: 'shell' }, header, nav, main);
app.append(shell);

function route() {
  const hash = location.hash.replace(/^#\/?/, '') || 'lab';
  const [path, query] = hash.split('?');
  const params = new URLSearchParams(query || '');
  current?.dispose();
  clear(main);
  const prod = path === 'production';
  shell.classList.toggle('prod-mode', prod);
  if (prod) {
    current = productionMode(params);
  } else {
    const r = ROUTES.find((x) => x.path === path) || ROUTES[0];
    current = r.make(params);
  }
  main.append(current.el);
  nav.querySelectorAll('a').forEach((a) => a.classList.toggle('active', (a as HTMLElement).dataset.path === path || (!path && a.dataset.path === 'lab')));
  window.scrollTo(0, 0);
}
window.addEventListener('hashchange', route);

async function pollStatus() {
  try {
    const s = await api.status();
    statusDevice.textContent = s.falcon_loaded?.length ? s.falcon_loaded.join(',').toUpperCase() : s.mps_available ? 'MPS (idle)' : 'CPU (idle)';
    statusMem.textContent = `${Math.round(s.rss_mb)} MB`;
    const live = s.live?.running;
    statusCam.textContent = live ? 'LIVE ●' : 'OFF';
    camCell.classList.toggle('live', !!live);
  } catch {
    statusDevice.textContent = 'OFFLINE';
  }
}

async function boot() {
  try {
    const reg = await api.registry();
    (window as unknown as { __phantomRegistry: unknown }).__phantomRegistry = reg;
    statusModels.textContent = `${(reg.core_weight_bytes / 1e6).toFixed(1)} MB core`;
  } catch { statusModels.textContent = '—'; }
  route();
  void pollStatus();
  setInterval(pollStatus, 2500);
}
void boot();

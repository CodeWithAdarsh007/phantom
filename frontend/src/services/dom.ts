// Tiny DOM helpers: no framework, explicit updates.
type Attrs = Record<string, unknown> & { class?: string; style?: string; dataset?: Record<string, string> };
type Child = Node | string | number | null | undefined | false | Child[];

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Attrs | null = null, ...children: Child[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === 'class') el.className = String(v);
      else if (k === 'style') el.setAttribute('style', String(v));
      else if (k === 'dataset') Object.assign(el.dataset, v as Record<string, string>);
      else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
      else if (k in el && typeof v !== 'string') (el as unknown as Record<string, unknown>)[k] = v;
      else el.setAttribute(k, v === true ? '' : String(v));
    }
  }
  append(el, children);
  return el;
}

export function append(el: Element, children: Child[]): void {
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    if (Array.isArray(c)) append(el, c);
    else el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

export function clear(el: Element): void { while (el.firstChild) el.removeChild(el.firstChild); }

export function toast(msg: string, kind: 'ok' | 'err' | '' = '', ms = 4200): void {
  let host = document.querySelector('.toasts');
  if (!host) { host = h('div', { class: 'toasts' }); document.body.append(host); }
  const t = h('div', { class: `toast ${kind}`, role: 'status' }, msg);
  host.append(t);
  setTimeout(() => t.remove(), ms);
}

export const fmt = {
  mb: (b: number | null | undefined, d = 1) => (b == null ? '—' : (b / 1e6).toFixed(d)),
  ms: (v: number | null | undefined, d = 0) => (v == null ? '—' : v.toFixed(d)),
  db: (v: number | null | undefined, d = 1) => (v == null ? '—' : `${v > 0 ? '+' : ''}${v.toFixed(d)}`),
  time: (s: number) => {
    if (!isFinite(s)) return '0:00.0';
    const m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(1).padStart(4, '0')}`;
  },
  int: (v: number | null | undefined) => (v == null ? '—' : v.toLocaleString('en-US')),
  pct: (v: number | null | undefined, d = 0) => (v == null ? '—' : `${(v * 100).toFixed(d)}%`),
};

export function speakerColor(i: number): string {
  return ['#D7FF38', '#76B8FF', '#C3AEFF', '#FF9F5A', '#5AF2C8', '#FF7AC6'][(i - 1) % 6];
}

export function download(url: string, name?: string): void {
  const a = h('a', { href: url, download: name || '' });
  document.body.append(a);
  a.click();
  a.remove();
}

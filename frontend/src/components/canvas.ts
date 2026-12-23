// Canvas views drawn only from real data (peaks, spectrogram dB arrays, tracked boxes).
import type { Tracks } from '../services/api';

export function fitCanvas(c: HTMLCanvasElement): CanvasRenderingContext2D {
  const r = c.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(r.width * dpr)), hgt = Math.max(1, Math.round(r.height * dpr));
  if (c.width !== w || c.height !== hgt) { c.width = w; c.height = hgt; }
  const ctx = c.getContext('2d')!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

export function drawWaveform(c: HTMLCanvasElement, peaks: number[], color: string, opts: {
  progress?: number; dim?: boolean; bg?: string; scale?: number; activity?: number[] } = {}) {
  const ctx = fitCanvas(c);
  const w = c.clientWidth, hgt = c.clientHeight;
  ctx.fillStyle = opts.bg ?? '#181818';
  ctx.fillRect(0, 0, w, hgt);
  if (!peaks.length) return;
  const mid = hgt / 2;
  const n = peaks.length;
  const scale = opts.scale ?? 1;
  const p = opts.progress ?? -1;
  for (let x = 0; x < w; x++) {
    const i0 = Math.floor((x / w) * n), i1 = Math.max(i0 + 1, Math.floor(((x + 1) / w) * n));
    let m = 0;
    for (let i = i0; i < i1 && i < n; i++) m = Math.max(m, peaks[i]);
    const a = Math.min(mid - 1, m * scale * (mid - 2));
    const played = p >= 0 && x / w <= p;
    ctx.fillStyle = opts.dim ? '#4a4a46' : played ? color : shade(color);
    ctx.fillRect(x, mid - a, 1, Math.max(1, 2 * a));
  }
  if (p >= 0) {
    ctx.fillStyle = '#EAECE7';
    ctx.fillRect(Math.round(p * w) - 1, 0, 2, hgt);
  }
}

function shade(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  const r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
  return `rgba(${r},${g},${b},0.42)`;
}

// Perceptual-ish ramp: black -> violet -> blue -> lime -> white (PHANTOM palette)
const RAMP: [number, number, number][] = [[24, 24, 24], [70, 50, 110], [118, 184, 255], [215, 255, 56], [250, 255, 230]];
function ramp(t: number): [number, number, number] {
  t = Math.max(0, Math.min(1, t)) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(t)), f = t - i;
  const a = RAMP[i], b = RAMP[i + 1];
  return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
}

export function drawSpectrogram(c: HTMLCanvasElement, db: number[][], floor = -90, progress = -1) {
  const bins = db.length, frames = db[0]?.length ?? 0;
  const ctx = fitCanvas(c);
  const w = c.clientWidth, hgt = c.clientHeight;
  if (!bins || !frames) { ctx.fillStyle = '#181818'; ctx.fillRect(0, 0, w, hgt); return; }
  const img = ctx.createImageData(frames, bins);
  for (let f = 0; f < bins; f++) {
    const row = db[f];
    const y = bins - 1 - f;
    for (let t = 0; t < frames; t++) {
      const v = (row[t] - floor) / -floor;
      const [r, g, b] = ramp(v * 1.15);
      const o = (y * frames + t) * 4;
      img.data[o] = r; img.data[o + 1] = g; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
  }
  const off = document.createElement('canvas');
  off.width = frames; off.height = bins;
  off.getContext('2d')!.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, w, hgt);
  if (progress >= 0) { ctx.fillStyle = '#FF6464'; ctx.fillRect(Math.round(progress * w) - 1, 0, 2, hgt); }
}

export interface OverlayOpts {
  t: number; names: Record<string, string>; colors: Record<string, string>; muted: Set<string>; soloed: Set<string>;
  showLips: boolean; showMouthBox: boolean; states?: Record<string, string>; big?: boolean; fit?: 'contain' | 'cover';
}

/** Draws tracked boxes for the slot at time t; returns hit regions (display px) for click-to-solo. */
export function drawOverlay(c: HTMLCanvasElement, video: HTMLVideoElement, tracks: Tracks | null, o: OverlayOpts) {
  const ctx = fitCanvas(c);
  const cw = c.clientWidth, ch = c.clientHeight;
  ctx.clearRect(0, 0, cw, ch);
  const hits: { key: string; x: number; y: number; w: number; h: number }[] = [];
  if (!tracks || !video.videoWidth) return hits;
  // video is letterboxed (object-fit: contain) inside the element
  const vw = video.videoWidth, vh = video.videoHeight;
  const s = o.fit === 'cover' ? Math.max(cw / vw, ch / vh) : Math.min(cw / vw, ch / vh);
  const ox = (cw - vw * s) / 2, oy = (ch - vh * s) / 2;
  const [fw] = tracks.frame_size;
  const k = (vw / fw) * s; // analysis frame px -> display px
  const slot = Math.floor(o.t * tracks.fps);
  const labels: { label: string; x: number; top: number; below: number; w: number; h: number; fs: number; tx: number; fill: string }[] = [];
  for (const [key, tr] of Object.entries(tracks.speakers)) {
    const box = tr.boxes[slot];
    if (!box || box[0] == null) continue;
    const [x0, y0, x1, y1] = box as number[];
    const x = ox + x0 * k, y = oy + y0 * k, w = (x1 - x0) * k, hh = (y1 - y0) * k;
    const color = o.colors[key] || '#D7FF38';
    const muted = o.muted.has(key);
    const solo = o.soloed.has(key);
    const lw = o.big ? 6 : 4;
    ctx.lineWidth = lw;
    ctx.strokeStyle = '#181818';
    ctx.strokeRect(x - lw / 2 - 1, y - lw / 2 - 1, w + lw + 2, hh + lw + 2);
    ctx.strokeStyle = muted ? '#FF6464' : color;
    if (muted) ctx.setLineDash([10, 7]);
    ctx.strokeRect(x, y, w, hh);
    ctx.setLineDash([]);
    if (o.showMouthBox) {
      const m = tr.mouth[slot];
      if (m && m[0] != null) {
        const [mx, my, side] = m as number[];
        ctx.lineWidth = 2; ctx.strokeStyle = '#EAECE7';
        ctx.strokeRect(ox + (mx - side / 2) * k, oy + (my - side / 2) * k, side * k, side * k);
      }
    }
    if (o.showLips) {
      const lips = tr.lips[String(slot)];
      if (lips && lips.length) {
        ctx.beginPath();
        lips.forEach(([lx, ly], i) => (i ? ctx.lineTo(ox + lx * k, oy + ly * k) : ctx.moveTo(ox + lx * k, oy + ly * k)));
        ctx.closePath(); ctx.lineWidth = 2; ctx.strokeStyle = color; ctx.stroke();
      }
    }
    const fs = o.big ? 22 : 14;
    ctx.font = `800 ${fs}px Poppins, sans-serif`;
    const state = o.states?.[key];
    const label = `${o.names[key] || 'SPEAKER ' + key}${muted ? ' · MUTED' : solo ? ' · SOLO' : ''}${state ? ' · ' + state : ''}`.toUpperCase();
    const tw = ctx.measureText(label).width + 14;
    labels.push({ label, x: x - lw / 2 - 1, top: y - fs - 14, below: y + hh + lw + 2, w: tw + 4, h: fs + 12, fs, tx: lw / 2 + 7, fill: muted ? '#FF6464' : color });
    hits.push({ key, x, y, w, h: hh });
  }
  // Labels go on after every box so none is drawn over; when faces sit close
  // together a label that would cover a placed one moves below its box, then
  // steps away until it is clear.
  const placed: { x: number; y: number; w: number; h: number }[] = [];
  const clash = (r: { x: number; y: number; w: number; h: number }) =>
    placed.some((p) => r.x < p.x + p.w && p.x < r.x + r.w && r.y < p.y + p.h && p.y < r.y + r.h);
  for (const L of labels) {
    const at = (y: number) => ({ x: L.x, y: Math.max(0, y), w: L.w, h: L.h });
    let r = at(L.top);
    if (clash(r)) r = at(L.below);
    for (let i = 1; clash(r) && i < 6; i++) r = at(L.top - i * (L.h + 2));
    placed.push(r);
    ctx.fillStyle = '#181818'; ctx.fillRect(r.x, r.y, L.w, L.h);
    ctx.fillStyle = L.fill; ctx.fillRect(r.x + 2, r.y + 2, L.w - 4, L.h - 4);
    ctx.fillStyle = '#181818'; ctx.fillText(L.label, r.x + L.tx, r.y + L.fs + 3);
  }
  return hits;
}

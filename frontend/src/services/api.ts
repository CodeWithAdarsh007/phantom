// Typed client for the PHANTOM local API. All data shown in the UI comes from here.
export interface Speaker {
  index: number; name: string; color: string; tracklets: number[]; visible_fraction: number;
  first_seen_s: number | null; reacquisitions: number; rms_db?: number; peak?: number;
}
export interface Job { id: string; kind: string; target: string; status: string; progress: number; stage: string; text: string; error: string | null; elapsed: number }
export interface Session {
  id: string; name: string; status: string; created: string; duration: number; n_speakers: number;
  classification: string; error?: string | null; media?: Record<string, unknown>; settings?: Record<string, unknown>;
  speakers?: Speaker[]; sync?: Record<string, number | boolean>; tracking?: Record<string, unknown>;
  extraction?: { backend: string; device: string; inference_ms_per_speaker: number[]; rtf_per_speaker: number[];
    windows: { input: number[]; kept: number[] }[]; chunk_seconds: number; context_seconds: number; model_load_s: number };
  identity?: Identity; enhancement?: { available: boolean; seconds?: Record<string, number>; error?: string };
  cross_track_similarity?: number[][]; residual?: { rms_db: number; note: string }; timings_s?: Record<string, number>;
  transcripts?: { speakers: string[]; model: string }; jobs?: Job[]; cache_hit?: boolean; preview_shift_s?: number;
}
export interface Identity {
  available: boolean; error?: string; model?: string; voiceprint_similarity?: number[][]; enroll_seconds?: number[];
  timeline?: { t0: number; state: string; self?: number; best?: number; margin?: number; scores?: number[] }[][];
  state_counts?: Record<string, number>; projection?: { method: string; points: { speaker: number; kind: string; x: number; y: number }[] };
  segment_seconds?: number;
}
export interface Tracks {
  frame_size: [number, number]; fps: number;
  speakers: Record<string, { visible: number[]; boxes: (number | null)[][]; mouth: (number | null)[][]; yaw: (number | null)[]; mouth_open: (number | null)[]; lips: Record<string, number[][]>; tracklets: number[] }>;
}

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method, headers: {} };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) { init.body = JSON.stringify(body); (init.headers as Record<string, string>)['Content-Type'] = 'application/json'; }
  const r = await fetch(url, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { const j = await r.json(); msg = j.detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  const ct = r.headers.get('content-type') || '';
  return (ct.includes('json') ? r.json() : (r.text() as unknown)) as Promise<T>;
}

export const api = {
  health: (deep = false) => req<Record<string, any>>('GET', `/api/health${deep ? '?deep=1' : ''}`),
  status: () => req<Record<string, any>>('GET', '/api/status'),
  registry: () => req<Record<string, any>>('GET', '/api/registry'),
  devices: () => req<Record<string, any>>('GET', '/api/devices'),
  sessions: () => req<{ sessions: Session[]; jobs: Job[] }>('GET', '/api/sessions'),
  session: (id: string) => req<Session>('GET', `/api/sessions/${id}`),
  upload: (fd: FormData) => req<{ session: Session; job: Job | null; cache_hit: boolean }>('POST', '/api/sessions', fd),
  patch: (id: string, body: unknown) => req<Session>('PATCH', `/api/sessions/${id}`, body),
  remove: (id: string) => req('DELETE', `/api/sessions/${id}`),
  removeDerived: (id: string, what: string) => req<{ removed: string[] }>('DELETE', `/api/sessions/${id}/derived/${what}`),
  reprocess: (id: string, body: unknown) => req<{ job: Job }>('POST', `/api/sessions/${id}/process`, body),
  job: (id: string) => req<Job>('GET', `/api/jobs/${id}`),
  cancel: (id: string) => req('POST', `/api/jobs/${id}/cancel`),
  json: <T>(id: string, name: string) => req<T>('GET', `/api/sessions/${id}/json/${name}`),
  spectrogram: (id: string, track: string, enhanced = false, maxFrames = 1200) =>
    req<{ meta: { bins: number; frames: number; frame_seconds: number; freq_max_hz: number; floor_db: number }; db: number[][] }>(
      'GET', `/api/sessions/${id}/spectrogram/${track}?enhanced=${enhanced}&max_frames=${maxFrames}`),
  mix: (id: string, body: unknown) => req<{ wav: string; mp4?: string; report: Record<string, unknown> }>('POST', `/api/sessions/${id}/mix`, body),
  enhance: (id: string) => req<{ job: Job }>('POST', `/api/sessions/${id}/enhance`),
  transcribe: (id: string, body: unknown) => req<{ job: Job }>('POST', `/api/sessions/${id}/transcribe`, body),
  production: (id: string, body: unknown) => req<{ job: Job }>('POST', `/api/sessions/${id}/production`, body),
  benchmarks: () => req<Record<string, any>>('GET', '/api/benchmarks'),
  command: (text: string, n: number) => req<Record<string, any>>('POST', '/api/command', { text, n_speakers: n }),
  file: (id: string, rel: string) => `/api/sessions/${id}/file/${rel}`,
  experiments: () => req<{ experiments: Record<string, any>[] }>('GET', '/api/experiments'),
  createExperiment: (fd: FormData) => req<{ job: Job }>('POST', '/api/experiments', fd),
  processExperiment: (id: string) => req<{ session: Session; job: Job | null; cache_hit: boolean }>('POST', `/api/experiments/${id}/process`),
  evaluateExperiment: (id: string) => req<{ job: Job }>('POST', `/api/experiments/${id}/evaluate`),
  experimentProduction: (id: string) => req<{ job: Job }>('POST', `/api/experiments/${id}/production`),
  experimentAudio: (id: string, name: string) => `/api/experiments/${id}/audio/${name}`,
};

export async function waitJob(id: string, onTick: (j: Job) => void, intervalMs = 400): Promise<Job> {
  for (;;) {
    const j = await api.job(id);
    onTick(j);
    if (['done', 'failed', 'cancelled'].includes(j.status)) return j;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}

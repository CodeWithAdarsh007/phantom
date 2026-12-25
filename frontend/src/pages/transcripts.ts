import { api, waitJob, type Session } from '../services/api';
import { h, clear, fmt, toast, download } from '../services/dom';
import { getCurrentSession, setCurrentSession } from '../services/state';
import type { Page } from './videolab';

interface Seg { start: number; end: number; text: string; word_prob_mean?: number | null; low_confidence_words?: string[]; uncertain: boolean; identity?: string }
interface TrSpk { segments: Seg[]; language: string; language_probability: number; model: string; seconds: number }

export function transcriptsPage(params: URLSearchParams): Page {
  const root = h('div', { class: 'page' });
  let disposed = false;
  let audio: HTMLAudioElement | null = null;
  root.append(h('div', { class: 'page-title' }, h('h1', null, 'Transcripts'),
    h('span', { class: 'sub' }, 'optional · Whisper-small (local, CPU) on each extracted track · machine transcription, never edited by PHANTOM')));
  const picker = h('select', { class: 'input' }) as HTMLSelectElement;
  const lang = h('select', { class: 'input' }, h('option', { value: '' }, 'auto-detect'), h('option', { value: 'en' }, 'English'), h('option', { value: 'hi' }, 'Hindi / Hinglish')) as HTMLSelectElement;
  const search = h('input', { class: 'input', placeholder: 'search transcripts…' }) as HTMLInputElement;
  const body = h('div', { class: 'stack' });
  root.append(h('div', { class: 'toolbar' }, h('div', { class: 'field' }, h('label', null, 'Session'), picker), h('div', { class: 'field' }, h('label', null, 'Language'), lang),
    h('div', { class: 'field', style: 'flex:1;min-width:200px' }, h('label', null, 'Search'), search)), body);
  let session: Session | null = null;
  let data: { speakers: Record<string, TrSpk>; note?: string } | null = null;
  let tab = '';

  async function init() {
    const { sessions } = await api.sessions();
    const ready = sessions.filter((s) => s.status === 'ready');
    ready.forEach((s) => picker.append(h('option', { value: s.id }, `${s.name} · ${fmt.time(s.duration)}`)));
    const want = params.get('session') || getCurrentSession();
    if (want && ready.some((s) => s.id === want)) picker.value = want;
    picker.onchange = () => { setCurrentSession(picker.value); void load(); };
    search.oninput = () => renderBody();
    if (picker.value) void load(); else body.append(h('div', { class: 'empty' }, h('h3', null, 'No processed session'), 'Process a video in the Video Lab first.'));
  }

  async function load() {
    session = await api.session(picker.value);
    data = await api.json<typeof data>(picker.value, 'transcripts').catch(() => null);
    tab = tab && session.speakers?.some((s) => String(s.index) === tab) ? tab : String(session.speakers?.[0]?.index ?? '');
    audio?.pause();
    audio = null;
    renderBody();
  }

  function renderBody() {
    if (disposed || !session) return;
    clear(body);
    const sp = session.speakers || [];
    const run = async (which: number[]) => {
      try {
        const r = await api.transcribe(session!.id, { speakers: which, language: lang.value || null });
        toast('Transcribing locally… (first run loads Whisper-small, ~10 s)');
        const j = await waitJob(r.job.id, () => undefined, 800);
        if (j.status !== 'done') throw new Error(j.error || j.status);
        toast('Transcript ready.', 'ok');
        await load();
      } catch (e) { toast(`Transcription failed: ${(e as Error).message}`, 'err', 9000); }
    };
    body.append(h('div', { class: 'btn-row' },
      h('button', { class: 'btn primary', onclick: () => run(sp.map((s) => s.index)) }, 'Transcribe all speakers'),
      ...sp.map((s) => h('button', { class: 'btn small', onclick: () => run([s.index]) }, `only ${s.name}`)),
      data ? h('button', { class: 'btn small danger', onclick: async () => { if (!confirm('Delete all transcripts of this session?')) return; await api.removeDerived(session!.id, 'transcripts'); toast('Transcripts deleted.', 'ok'); await load(); } }, 'Delete transcripts') : null));
    if (!data) { body.append(h('div', { class: 'empty' }, h('h3', null, 'No transcript yet'), 'Run transcription above. Nothing is generated until you ask.')); return; }
    const tabs = h('div', { class: 'tabs' }, ...sp.map((s) => h('button', { class: tab === String(s.index) ? 'on' : '', style: `--c:${s.color}`, onclick: () => { tab = String(s.index); renderBody(); } }, s.name)),
      h('button', { class: tab === 'all' ? 'on' : '', onclick: () => { tab = 'all'; renderBody(); } }, 'All, by time'));
    body.append(tabs);
    const q = search.value.trim().toLowerCase();
    const lines: { spk: string; seg: Seg }[] = [];
    for (const [k, v] of Object.entries(data.speakers)) if (tab === 'all' || tab === k) v.segments.forEach((seg) => lines.push({ spk: k, seg }));
    lines.sort((a, b) => a.seg.start - b.seg.start);
    const shown = q ? lines.filter((l) => l.seg.text.toLowerCase().includes(q)) : lines;
    const tr = tab !== 'all' ? data.speakers[tab] : null;
    const panel = h('div', { class: 'panel' }, h('div', { class: 'panel-head' },
      h('h2', null, tab === 'all' ? 'All speakers' : sp.find((s) => String(s.index) === tab)?.name || ''),
      h('span', { class: 'tag' }, tr ? `${tr.model} · language ${tr.language} (p=${tr.language_probability}) · ${tr.seconds}s` : `${shown.length} segments`)),
      h('div', null, ...(shown.length ? shown.map(({ spk, seg }) => {
        const color = sp.find((s) => String(s.index) === spk)?.color || '#EAECE7';
        const text = q ? highlight(seg.text, q) : seg.text;
        return h('div', { class: `seg-line ${seg.uncertain ? 'unc' : ''}`, style: `border-left:10px solid ${color}` },
          h('span', { class: 'ts', onclick: () => playAt(spk, seg.start) }, `${fmt.time(seg.start)}–${fmt.time(seg.end)}`),
          h('span', { class: 'tx' }, text),
          h('span', { style: 'display:flex;gap:4px' },
            seg.uncertain ? h('span', { class: 'badge', title: `mean word probability ${seg.word_prob_mean ?? '—'} (uncalibrated)${seg.low_confidence_words?.length ? ' · unsure: ' + seg.low_confidence_words.join(', ') : ''}` }, 'low confidence') : null,
            seg.identity && seg.identity !== 'VERIFIED' ? h('span', { class: `badge state-${seg.identity}`, title: 'voice consistency of the overlapping 3 s segment with this channel\'s session voiceprint (uncalibrated, not identity verification)' }, seg.identity === 'MISMATCH' ? 'maybe another voice' : seg.identity.toLowerCase()) : null));
      }) : [h('div', { class: 'empty small' }, q ? 'No match.' : 'Whisper returned no speech for this track.')])));
    body.append(panel, h('div', { class: 'btn-row' },
      h('button', { class: 'btn small', onclick: () => exportTxt(lines, false) }, '↓ TXT'), h('button', { class: 'btn small', onclick: () => exportTxt(lines, true) }, '↓ SRT')),
      h('div', { class: 'note' }, data.note || ''));
  }

  function highlight(text: string, q: string) {
    const i = text.toLowerCase().indexOf(q);
    if (i < 0) return text;
    return h('span', null, text.slice(0, i), h('mark', null, text.slice(i, i + q.length)), text.slice(i + q.length));
  }
  function playAt(spk: string, t: number) {
    if (!session) return;
    audio?.pause();
    audio = new Audio(api.file(session.id, `audio/speaker_${spk.padStart(2, '0')}.wav`));
    audio.currentTime = t;
    void audio.play();
  }
  function exportTxt(lines: { spk: string; seg: Seg }[], srt: boolean) {
    const names = Object.fromEntries((session?.speakers || []).map((s) => [String(s.index), s.name]));
    const ts = (s: number) => { const d = new Date(s * 1000).toISOString().slice(11, 23); return d.replace('.', ','); };
    const out = srt ? lines.map((l, i) => `${i + 1}\n${ts(l.seg.start)} --> ${ts(l.seg.end)}\n${names[l.spk]}: ${l.seg.text}${l.seg.uncertain ? ' [low confidence]' : ''}\n`).join('\n')
      : lines.map((l) => `[${fmt.time(l.seg.start)}] ${names[l.spk]}: ${l.seg.text}${l.seg.uncertain ? ' [low confidence]' : ''}${l.seg.identity === 'MISMATCH' ? ' [voice check: maybe another speaker]' : ''}`).join('\n');
    download(URL.createObjectURL(new Blob([out], { type: 'text/plain' })), `${session?.name || 'transcript'}.${srt ? 'srt' : 'txt'}`);
  }
  void init();
  return { el: root, dispose() { disposed = true; audio?.pause(); } };
}

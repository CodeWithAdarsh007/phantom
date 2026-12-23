// PHANTOM Reality Mixer (browser). Same rules as backend/mixing/mixer.py:
//   out = master * limiter( sum_i g_i * s_i )   or the original mixture in bypass.
// Mute always wins; with any solo active only soloed channels play. Gains ramp (~30 ms) so changes
// never click; bypass and enhanced A/B use equal-power crossfades and keep the playback position.
// The AudioContext clock is the master clock; the <video> element follows it.

export interface ChannelState { gain: number; mute: boolean; solo: boolean }
export interface MixerSnapshot {
  channels: Record<string, ChannelState>; master: number; bypass: boolean; enhanced: boolean; limiter: boolean; rate: number;
}

interface Chan {
  key: string; raw: AudioBuffer | null; enh: AudioBuffer | null;
  gain: GainNode; rawGain: GainNode; enhGain: GainNode; analyser: AnalyserNode;
  srcRaw?: AudioBufferSourceNode; srcEnh?: AudioBufferSourceNode; state: ChannelState;
}

const TC = 0.012; // setTargetAtTime constant: ~95% in 36 ms

export class RealityMixer {
  ctx: AudioContext;
  private chans = new Map<string, Chan>();
  private original: Chan | null = null;
  private procBus: GainNode; private origBus: GainNode; private master: GainNode; private limiter: DynamicsCompressorNode;
  private outAnalyser: AnalyserNode;
  private startCtx = 0; private startPos = 0; private playing = false; private _rate = 1;
  duration = 0;
  bypass = false; enhanced = false; limiterOn = true;
  private video: HTMLVideoElement | null = null;
  private syncTimer: number | null = null;
  onEnded: (() => void) | null = null;
  onChange: (() => void) | null = null;
  automation: { t: number; channel: string; gain: number }[] = [];
  recordAutomation = false;

  constructor() {
    this.ctx = new AudioContext({ latencyHint: 'playback' });
    this.procBus = this.ctx.createGain();
    this.origBus = this.ctx.createGain();
    this.origBus.gain.value = 0;
    this.master = this.ctx.createGain();
    this.limiter = this.ctx.createDynamicsCompressor();
    // conservative brick-wall-ish limiter: -1 dBFS threshold, fast attack, 20:1
    this.limiter.threshold.value = -1; this.limiter.knee.value = 0; this.limiter.ratio.value = 20;
    this.limiter.attack.value = 0.002; this.limiter.release.value = 0.15;
    this.outAnalyser = this.ctx.createAnalyser(); this.outAnalyser.fftSize = 1024;
    this.procBus.connect(this.master); this.origBus.connect(this.master);
    this.master.connect(this.limiter); this.limiter.connect(this.outAnalyser); this.outAnalyser.connect(this.ctx.destination);
  }

  private makeChan(key: string, raw: AudioBuffer | null, enh: AudioBuffer | null, bus: AudioNode): Chan {
    const gain = this.ctx.createGain(), rawGain = this.ctx.createGain(), enhGain = this.ctx.createGain();
    const analyser = this.ctx.createAnalyser(); analyser.fftSize = 512;
    rawGain.gain.value = this.enhanced && enh ? 0 : 1; enhGain.gain.value = this.enhanced && enh ? 1 : 0;
    rawGain.connect(gain); enhGain.connect(gain); gain.connect(analyser); analyser.connect(bus);
    return { key, raw, enh, gain, rawGain, enhGain, analyser, state: { gain: 1, mute: false, solo: false } };
  }

  async decode(url: string): Promise<AudioBuffer> {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`audio ${r.status}`);
    return this.ctx.decodeAudioData(await r.arrayBuffer());
  }

  setOriginal(raw: AudioBuffer, enh: AudioBuffer | null) {
    this.original = this.makeChan('original', raw, enh, this.origBus);
    this.duration = raw.duration;
  }

  addChannel(key: string, raw: AudioBuffer, enh: AudioBuffer | null) {
    this.chans.set(key, this.makeChan(key, raw, enh, this.procBus));
    this.applyGains(true);
  }

  setEnhancedBuffer(key: string, enh: AudioBuffer) {
    const c = key === 'original' ? this.original : this.chans.get(key);
    if (c) c.enh = enh;
    if (this.playing) this.restart();
  }

  keys(): string[] { return [...this.chans.keys()]; }
  state(key: string): ChannelState { return this.chans.get(key)!.state; }
  hasEnhanced(): boolean { return [...this.chans.values()].every((c) => !!c.enh) && this.chans.size > 0; }

  effectiveGain(key: string): number {
    const anySolo = [...this.chans.values()].some((c) => c.state.solo && !c.state.mute);
    const s = this.chans.get(key)!.state;
    return !s.mute && (s.solo || !anySolo) ? s.gain : 0;
  }

  private applyGains(immediate = false) {
    const now = this.ctx.currentTime;
    for (const [k, c] of this.chans) {
      const g = this.effectiveGain(k);
      if (immediate) c.gain.gain.setValueAtTime(g, now); else c.gain.gain.setTargetAtTime(g, now, TC);
      if (this.recordAutomation && this.playing) this.automation.push({ t: this.position(), channel: k, gain: g });
    }
    const p = this.bypass ? 0 : 1;
    // equal-power A/B between processed and original buses
    this.procBus.gain.setTargetAtTime(Math.sin(p * Math.PI / 2), now, TC);
    this.origBus.gain.setTargetAtTime(Math.cos(p * Math.PI / 2), now, TC);
    this.onChange?.();
  }

  set(key: string, patch: Partial<ChannelState>) {
    const c = this.chans.get(key);
    if (!c) return;
    Object.assign(c.state, patch);
    c.state.gain = Math.max(0, Math.min(2, c.state.gain));
    this.applyGains();
  }

  soloOnly(key: string) {
    for (const [k, c] of this.chans) { c.state.solo = k === key; c.state.mute = false; }
    this.applyGains();
  }

  restoreAll() {
    for (const c of this.chans.values()) c.state = { gain: 1, mute: false, solo: false };
    this.bypass = false;
    this.applyGains();
  }

  setBypass(on: boolean) { this.bypass = on; this.applyGains(); }
  setMaster(v: number) { this.master.gain.setTargetAtTime(Math.max(0, Math.min(2, v)), this.ctx.currentTime, TC); }
  setLimiter(on: boolean) {
    this.limiterOn = on;
    this.limiter.threshold.value = on ? -1 : 0;
    this.limiter.ratio.value = on ? 20 : 1;
  }

  setEnhanced(on: boolean) {
    this.enhanced = on;
    const now = this.ctx.currentTime;
    for (const c of [...this.chans.values(), ...(this.original ? [this.original] : [])]) {
      const useEnh = on && !!c.enh;
      c.rawGain.gain.setTargetAtTime(useEnh ? 0 : 1, now, TC);
      c.enhGain.gain.setTargetAtTime(useEnh ? 1 : 0, now, TC);
    }
    this.onChange?.();
  }

  get rate() { return this._rate; }
  setRate(r: number) {
    const pos = this.position();
    this._rate = r;
    if (this.video) this.video.playbackRate = r;
    if (this.playing) { this.stopSources(); this.startAt(pos); }
  }

  attachVideo(v: HTMLVideoElement | null) { this.video = v; if (v) { v.muted = true; v.playbackRate = this._rate; } }

  position(): number {
    if (!this.playing) return this.startPos;
    return Math.min(this.duration, this.startPos + (this.ctx.currentTime - this.startCtx) * this._rate);
  }

  isPlaying() { return this.playing; }

  private startSource(c: Chan, offset: number, when: number) {
    for (const which of ['raw', 'enh'] as const) {
      const buf = which === 'raw' ? c.raw : c.enh;
      if (!buf) continue;
      const s = this.ctx.createBufferSource();
      s.buffer = buf; s.playbackRate.value = this._rate;
      s.connect(which === 'raw' ? c.rawGain : c.enhGain);
      s.start(when, Math.min(offset, buf.duration));
      if (which === 'raw') c.srcRaw = s; else c.srcEnh = s;
    }
  }

  private startAt(pos: number) {
    const when = this.ctx.currentTime + 0.04;
    for (const c of this.chans.values()) this.startSource(c, pos, when);
    if (this.original) this.startSource(this.original, pos, when);
    this.startCtx = when; this.startPos = pos; this.playing = true;
    if (this.video) {
      this.video.currentTime = pos;
      void this.video.play().catch(() => undefined);
    }
    this.startSync();
  }

  private stopSources() {
    for (const c of [...this.chans.values(), ...(this.original ? [this.original] : [])]) {
      for (const s of [c.srcRaw, c.srcEnh]) { try { s?.stop(); s?.disconnect(); } catch { /* already stopped */ } }
      c.srcRaw = c.srcEnh = undefined;
    }
  }

  async play() {
    if (this.ctx.state === 'suspended') await this.ctx.resume();
    if (this.playing) return;
    const pos = this.startPos >= this.duration - 0.05 ? 0 : this.startPos;
    this.startAt(pos);
    this.onChange?.();
  }

  pause() {
    if (!this.playing) return;
    const pos = this.position();
    this.stopSources(); this.playing = false; this.startPos = pos;
    this.video?.pause();
    this.stopSync();
    this.onChange?.();
  }

  seek(pos: number) {
    pos = Math.max(0, Math.min(this.duration, pos));
    if (this.playing) { this.stopSources(); this.startAt(pos); }
    else { this.startPos = pos; if (this.video) this.video.currentTime = pos; }
    this.onChange?.();
  }

  private restart() { const p = this.position(); this.stopSources(); this.startAt(p); }

  private startSync() {
    this.stopSync();
    this.syncTimer = window.setInterval(() => {
      const pos = this.position();
      if (pos >= this.duration - 0.01) { this.pause(); this.startPos = this.duration; this.onEnded?.(); return; }
      const v = this.video;
      if (v && !v.seeking && Math.abs(v.currentTime - pos) > 0.08) v.currentTime = pos; // keep picture on the audio clock
    }, 200);
  }
  private stopSync() { if (this.syncTimer) { clearInterval(this.syncTimer); this.syncTimer = null; } }

  level(key: string): number {
    const c = key === 'out' ? null : key === 'original' ? this.original : this.chans.get(key);
    const an = c ? c.analyser : this.outAnalyser;
    const data = new Float32Array(an.fftSize);
    an.getFloatTimeDomainData(data);
    let peak = 0;
    for (let i = 0; i < data.length; i++) peak = Math.max(peak, Math.abs(data[i]));
    return peak;
  }

  snapshot(): MixerSnapshot {
    const channels: Record<string, ChannelState> = {};
    for (const [k, c] of this.chans) channels[k] = { ...c.state };
    return { channels, master: this.master.gain.value, bypass: this.bypass, enhanced: this.enhanced, limiter: this.limiterOn, rate: this._rate };
  }

  dispose() {
    this.pause();
    this.stopSync();
    void this.ctx.close();
  }
}

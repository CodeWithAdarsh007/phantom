// Microphone capture at the AudioContext rate (16 kHz context). Posts 20 ms blocks with the index
// of their first sample, counted from the first captured sample, plus the context frame at which
// capture started so the page can map camera timestamps onto the same clock.
class PhantomCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Float32Array(320);
    this.fill = 0;
    this.index = 0;
    this.startFrame = -1;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    if (this.startFrame < 0) {
      this.startFrame = currentFrame;
      this.port.postMessage({ type: 'start', startFrame: currentFrame, sampleRate });
    }
    let i = 0;
    while (i < ch.length) {
      const n = Math.min(ch.length - i, this.buf.length - this.fill);
      this.buf.set(ch.subarray(i, i + n), this.fill);
      this.fill += n; i += n;
      if (this.fill === this.buf.length) {
        this.port.postMessage({ type: 'pcm', start: this.index, pcm: this.buf.slice(0) });
        this.index += this.buf.length;
        this.fill = 0;
      }
    }
    return true;
  }
}
registerProcessor('phantom-capture', PhantomCapture);

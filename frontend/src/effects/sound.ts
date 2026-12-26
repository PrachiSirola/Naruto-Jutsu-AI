// All sounds are synthesised here, so nothing is sampled or licensed. Times match shaders.ts.
type Shape = [time: number, value: number][];

export class Sound {
  private ctx = new AudioContext();
  private noise: AudioBuffer;
  private playing: GainNode | null = null;

  constructor() {
    this.noise = this.ctx.createBuffer(1, this.ctx.sampleRate * 3, this.ctx.sampleRate);
    const data = this.noise.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
  }

  close() { void this.ctx.close(); }

  play(id: string, age: number, length: number) {
    void this.ctx.resume();
    this.playing?.disconnect();
    const out = this.ctx.createGain();
    const limit = this.ctx.createDynamicsCompressor();
    out.gain.value = 0.7;
    out.connect(limit).connect(this.ctx.destination);
    this.playing = out;
    const zero = this.ctx.currentTime + 0.02 - age;

    const shape = (param: AudioParam, points: Shape) => points.forEach(([t, v], i) => {
      const at = Math.max(zero + t, this.ctx.currentTime);
      if (i === 0) param.setValueAtTime(v, at);
      else param.linearRampToValueAtTime(v, at);
    });
    const run = (source: AudioScheduledSourceNode, from: number, to: number) => {
      if (zero + to <= this.ctx.currentTime) return;
      source.start(Math.max(zero + from, this.ctx.currentTime));
      source.stop(zero + to);
    };
    const hiss = (type: BiquadFilterType, freq: Shape, gain: Shape, q = 0.7) => {
      const source = this.ctx.createBufferSource(), filter = this.ctx.createBiquadFilter(), level = this.ctx.createGain();
      source.buffer = this.noise;
      source.loop = true;
      filter.type = type;
      filter.Q.value = q;
      shape(filter.frequency, freq);
      shape(level.gain, gain);
      source.connect(filter).connect(level).connect(out);
      run(source, gain[0][0], gain[gain.length - 1][0]);
    };
    const tone = (type: OscillatorType, freq: Shape, gain: Shape) => {
      const source = this.ctx.createOscillator(), level = this.ctx.createGain();
      source.type = type;
      shape(source.frequency, freq);
      shape(level.gain, gain);
      source.connect(level).connect(out);
      run(source, gain[0][0], gain[gain.length - 1][0]);
    };
    const hit = (t: number, low: number, power: number, fade: number) => {
      tone("sine", [[t, low * 2.4], [t + fade, low * 0.6]], [[t, 0], [t + 0.01, power], [t + fade, 0]]);
      hiss("lowpass", [[t, 2600], [t + fade, 120]], [[t, 0], [t + 0.01, power * 0.8], [t + fade, 0]]);
    };

    if (id === "ember_burst") {
      hiss("lowpass", [[0, 150], [1.1, 900], [1.6, 1500], [length, 180]], [[0, 0], [1, 0.5], [1.6, 0.8], [length, 0]]);
      hit(1.6, 48, 1, 1.5);
      for (let t = 0.2; t < length - 0.5; t += 0.05 + Math.random() * 0.12)
        hiss("bandpass", [[t, 1500 + Math.random() * 3000]], [[t, 0.35 * Math.random()], [t + 0.02, 0]], 3);
    } else if (id === "stone_rampart") {
      hiss("lowpass", [[0, 90], [1, 230], [length, 80]], [[0, 0], [0.5, 0.9], [1.4, 0.5], [length - 0.8, 0.12], [length - 0.4, 0.6], [length, 0]]);
      for (let ring = 0; ring < 4; ring++) hit(0.35 + ring * 0.2 + 0.3, 40 - ring * 3, 0.85, 0.6);
      for (let i = 0; i < 26; i++) {
        const t = 0.6 + Math.random() * 1.7;
        hiss("bandpass", [[t, 500 + Math.random() * 1400]], [[t, 0.3 * Math.random()], [t + 0.05, 0]], 4);
      }
    } else if (id === "storm_fang") {
      tone("sawtooth", [[0, 70], [0.6, 118], [length, 100]], [[0, 0], [0.5, 0.11], [length - 0.4, 0.11], [length, 0]]);
      for (let t = 0.1; t < length - 0.3; t += 0.03 + Math.random() * 0.05) { // crackle and piercing chirps
        const f = 2200 + Math.random() * 3600, v = 0.12 + Math.random() * 0.4;
        hiss("bandpass", [[t, f], [t + 0.04, f * 1.5]], [[t, 0], [t + 0.004, v], [t + 0.045, 0]], 2.5);
        if (Math.random() > 0.5) tone("triangle", [[t, f], [t + 0.04, f * 1.6]], [[t, 0], [t + 0.01, 0.06], [t + 0.045, 0]]);
      }
      hit(0.45, 60, 0.6, 0.5);
    } else if (id === "shadow_clone") {
      const puffs = [0, 1, 2, 3].flatMap((i) => [0.45 + i * 0.28, length - 1.35 + i * 0.14]);
      for (const t of [0, ...puffs]) {
        hiss("bandpass", [[t, 1300], [t + 0.5, 260]], [[t, 0], [t + 0.015, 0.75], [t + 0.12, 0.3], [t + 0.7, 0]], 0.6);
        tone("sine", [[t, 190], [t + 0.12, 60]], [[t, 0], [t + 0.01, 0.5], [t + 0.16, 0]]);
      }
    }
  }
}

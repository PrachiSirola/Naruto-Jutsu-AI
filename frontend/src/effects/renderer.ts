import type { EngineState } from "../protocol";
import { PARTICLE_FRAGMENT, PARTICLE_VERTEX, SCREEN_FRAGMENT, SCREEN_VERTEX } from "./shaders";

const FX: Record<string, number> = { ember_burst: 1, stone_rampart: 2, storm_fang: 3, shadow_clone: 4 };
const PARTICLES = [0, 760, 420, 260, 0];
const ASPECT = 4 / 3;
const WIDTH = 960;
const HEIGHT = 720;

function program(gl: WebGL2RenderingContext, vertex: string, fragment: string) {
  const p = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(p, shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost())
      throw new Error(`Shader: ${gl.getShaderInfoLog(shader)}`);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost())
    throw new Error(`Shader link: ${gl.getProgramInfoLog(p)}`);
  const cache = new Map<string, WebGLUniformLocation | null>();
  const at = (name: string) => {
    if (!cache.has(name)) cache.set(name, gl.getUniformLocation(p, name));
    return cache.get(name)!;
  };
  return { p, at };
}

/** Draws the camera picture and, while a Jutsu is active, its effect at the display's frame rate. */
export class Renderer {
  private gl: WebGL2RenderingContext;
  private screen!: ReturnType<typeof program>;
  private particles!: ReturnType<typeof program>;
  private camera!: WebGLTexture;
  private mask!: WebGLTexture;
  private hasMask = false;
  private personX = 0.5;
  private cast: { id: string; n: number; start: number; length: number } | null = null;
  private hand = { x: ASPECT / 2, y: 0.4, size: 0.15 };
  private points = new Float32Array(84);
  private hands = 0;
  private loop = 0;
  private probe = new OffscreenCanvas(32, 24).getContext("2d", { willReadFrequently: true })!;

  constructor(private canvas: HTMLCanvasElement) {
    canvas.width = WIDTH;
    canvas.height = HEIGHT;
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("This browser has no WebGL 2, which the effects need.");
    this.gl = gl;
    this.setup();
    canvas.addEventListener("webglcontextlost", this.onLost);
    canvas.addEventListener("webglcontextrestored", this.onRestored);
  }

  private onLost = (e: Event) => e.preventDefault();
  private onRestored = () => this.setup();

  private setup() {
    const { gl } = this;
    this.screen = program(gl, SCREEN_VERTEX, SCREEN_FRAGMENT);
    this.particles = program(gl, PARTICLE_VERTEX, PARTICLE_FRAGMENT);
    gl.bindVertexArray(gl.createVertexArray());
    [this.camera, this.mask] = [0, 1].map((unit) => {
      const texture = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
      gl.generateMipmap(gl.TEXTURE_2D);
      return texture;
    }) as [WebGLTexture, WebGLTexture];
    this.hasMask = false;
  }

  /** New camera frame. Images must be decoded with imageOrientation "flipY". */
  frame(state: EngineState, image: ImageBitmap, mask: ImageBitmap | null) {
    this.upload(0, this.camera, image);
    this.hasMask = mask !== null;
    if (mask) {
      this.upload(1, this.mask, mask);
      this.findPerson(mask);
    }
    this.track(state);
    const { cast } = state;
    if (!cast) this.cast = null;
    else if (cast.n !== this.cast?.n)
      this.cast = { id: cast.id, n: cast.n, start: performance.now() - cast.age * 1000, length: cast.length };
    if (!this.cast) this.draw();
    else if (!this.loop) this.animate();
  }

  private upload(unit: number, texture: WebGLTexture, image: ImageBitmap) {
    const { gl } = this;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    if (this.cast || unit === 1) gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, this.cast || unit === 1 ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR);
  }

  private findPerson(mask: ImageBitmap) {
    this.probe.drawImage(mask, 0, 0, 32, 24);
    const { data } = this.probe.getImageData(0, 0, 32, 24);
    let sum = 0, weighted = 0;
    for (let i = 0; i < 32 * 24; i++) {
      const v = data[i * 4] > 128 ? 1 : 0;
      sum += v;
      weighted += v * ((i % 32) + 0.5);
    }
    if (sum > 10) this.personX += (weighted / sum / 32 - this.personX) * 0.15; // smooth: clones must not jitter
  }

  private track({ points }: EngineState) {
    if (points.length === 0) return; // hands lost: the effect stays where it was
    this.hands = Math.min(points.length, 2);
    let x = 0, y = 0, size = 0;
    for (let h = 0; h < this.hands; h++) {
      points[h].forEach(([px, py], i) => {
        this.points[(h * 21 + i) * 2] = px * ASPECT;
        this.points[(h * 21 + i) * 2 + 1] = 1 - py;
      });
      const at = (i: number) => [this.points[(h * 21 + i) * 2], this.points[(h * 21 + i) * 2 + 1]];
      const [wrist, knuckle] = [at(0), at(9)];
      x += knuckle[0] / this.hands;
      y += knuckle[1] / this.hands;
      size = Math.max(size, Math.hypot(knuckle[0] - wrist[0], knuckle[1] - wrist[1]));
    }
    const k = 0.45;
    this.hand.x += (x - this.hand.x) * k;
    this.hand.y += (y - this.hand.y) * k;
    this.hand.size += (Math.min(size, 0.4) - this.hand.size) * k;
  }

  private animate = () => {
    this.draw();
    this.loop = this.cast ? requestAnimationFrame(this.animate) : 0;
  };

  private draw() {
    const { gl, cast } = this;
    const t = cast ? (performance.now() - cast.start) / 1000 : 0;
    const fx = cast && t < cast.length ? FX[cast.id] ?? 0 : 0;
    gl.viewport(0, 0, WIDTH, HEIGHT);
    for (const { p, at } of fx && PARTICLES[fx] ? [this.screen, this.particles] : [this.screen]) {
      gl.useProgram(p);
      gl.uniform1i(at("uFx"), fx);
      gl.uniform1f(at("uT"), t);
      gl.uniform1f(at("uLen"), cast?.length ?? 1);
      gl.uniform2f(at("uHand"), this.hand.x, this.hand.y);
      gl.uniform1f(at("uSize"), this.hand.size);
      if (p === this.screen.p) {
        gl.uniform1i(at("uCam"), 0);
        gl.uniform1i(at("uMask"), 1);
        gl.uniform1i(at("uHasMask"), this.hasMask ? 1 : 0);
        gl.uniform1f(at("uPersonX"), this.personX);
        gl.uniform2fv(at("uPoints"), this.points);
        gl.uniform1i(at("uHands"), this.hands);
        gl.disable(gl.BLEND);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      } else {
        gl.uniform1f(at("uHeight"), HEIGHT);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
        gl.drawArrays(gl.POINTS, 0, PARTICLES[fx]);
      }
    }
  }

  dispose() {
    cancelAnimationFrame(this.loop);
    this.loop = 0;
    this.cast = null;
    this.canvas.removeEventListener("webglcontextlost", this.onLost);
    this.canvas.removeEventListener("webglcontextrestored", this.onRestored);
  }
}

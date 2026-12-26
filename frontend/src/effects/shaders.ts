// Coordinates: p.x runs 0..ASPECT, p.y runs 0..1 upwards. Times are seconds since the cast.
const COMMON = `#version 300 es
precision highp float;
uniform float uT, uLen;
uniform int uFx;            // 0 none, 1 ember, 2 stone, 3 storm, 4 clones
uniform vec2 uHand;         // smoothed point between the hands
uniform float uSize;        // hand size
const float ASPECT = 4.0 / 3.0;
float h11(float n) { return fract(sin(n * 127.1) * 43758.5453); }
float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float h31(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
`;

export const SCREEN_VERTEX = `#version 300 es
out vec2 vUv;
void main() {
  vUv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(vUv * 2.0 - 1.0, 0.0, 1.0);
}`;

export const SCREEN_FRAGMENT = `${COMMON}
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uCam, uMask;
uniform bool uHasMask;
uniform float uPersonX;     // horizontal centre of the person, 0..1
uniform vec2 uPoints[42];
uniform int uHands;

float noise(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h31(i), h31(i + vec3(1,0,0)), f.x), mix(h31(i + vec3(0,1,0)), h31(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(h31(i + vec3(0,0,1)), h31(i + vec3(1,0,1)), f.x), mix(h31(i + vec3(0,1,1)), h31(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float fbm(vec3 p) {
  float s = 0.0, a = 0.5;
  for (int i = 0; i < 5; i++) { s += a * noise(p); p = p * 2.03 + 11.7; a *= 0.5; }
  return s;
}
float fbm3(vec3 p) { return 0.5 * noise(p) + 0.27 * noise(p * 2.03 + 11.7) + 0.16 * noise(p * 4.1 + 23.1); }
float person(vec2 uv) {
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return 0.0;
  if (!uHasMask) return 0.0;
  return smoothstep(0.35, 0.75, texture(uMask, uv).r);
}
vec3 cam(vec2 uv) { return texture(uCam, clamp(uv, 0.001, 0.999)).rgb; }
float luma(vec3 c) { return dot(c, vec3(0.3, 0.59, 0.11)); }

// ---- Ember Burst: a volume of turbulent gas that burns, bursts and cools to smoke ----
vec3 blackbody(float t) {
  return vec3(smoothstep(0.0, 0.45, t) * 1.9, smoothstep(0.18, 0.85, t) * 1.25, smoothstep(0.55, 1.15, t) * 0.9);
}
vec3 ember(vec2 uv, vec2 p) {
  float charge = smoothstep(0.0, 1.0, uT), fly = smoothstep(1.1, 1.6, uT), burst = max(uT - 1.6, 0.0);
  float fade = 1.0 - smoothstep(uLen - 0.9, uLen, uT);
  vec2 c = mix(uHand, vec2(ASPECT * 0.5, 0.56), fly * 0.8);
  float R = charge * (0.08 + uSize * 0.5) * (1.0 + 0.6 * fly) + 0.62 * (1.0 - exp(-burst * 5.0));
  float heat = charge * exp(-burst * 1.1) * fade;

  float dc = length(p - c);
  float above = smoothstep(-0.1, 0.25, p.y - c.y);
  vec2 wobble = vec2(noise(vec3(p * 16.0 - vec2(0, uT * 5.0), uT)), noise(vec3(p * 16.0 - vec2(0, uT * 5.0), uT + 9.0))) - 0.5;
  vec2 bend = wobble * 0.035 * heat * smoothstep(R * 2.6 + 0.25, R * 0.6, dc - above * 0.12);
  float ring = burst > 0.0 ? exp(-pow((dc - burst * 2.4) * 11.0, 2.0)) * exp(-burst * 3.0) : 0.0;
  vec3 col = cam(uv + bend + normalize(p - c + 1e-4) * ring * 0.05);

  float flicker = 0.82 + 0.36 * noise(vec3(uT * 11.0, 0, 0));
  float light = heat * flicker * (1.0 + 2.5 * exp(-burst * 4.0) * step(0.001, burst));
  col = col * (1.0 - 0.45 * charge * fade) + col * vec3(1.0, 0.45, 0.13) * light * 2.6 / (1.0 + pow(dc / (0.2 + R * 0.6), 2.0));

  if (R > 0.005) {
    vec3 sum = vec3(0); float trans = 1.0;
    float j = h21(p * 731.0 + uT);
    for (int i = 0; i < 18; i++) {
      float z = 1.35 - (float(i) + j) * 0.15;
      vec3 q = vec3((p - c) / R, z);
      q.y *= q.y > 0.0 ? mix(0.55, 0.85, fly) : 1.15;      // flames reach upwards
      float n = fbm(q * 2.3 + vec3(0.0, -uT * 2.6, uT * 0.7));
      float d = 1.0 - length(q) + (n - 0.47) * 2.1 - burst * 0.24;
      if (d <= 0.0) continue;
      float temp = (d * 1.25 + (n - 0.45) * 0.7) * exp(-burst * 1.5);
      float a = 1.0 - exp(-d * 1.5);
      vec3 smoke = vec3(0.10, 0.09, 0.085) * (0.6 + n) + vec3(0.5, 0.17, 0.04) * heat * 0.35 * exp(-burst * 2.0);
      sum += trans * a * (blackbody(temp) * heat * 1.5 * exp(-burst * 1.6) + smoke * smoothstep(0.0, 0.5, burst));
      trans *= 1.0 - a * mix(0.5, 0.62, smoothstep(0.0, 0.6, burst));
      if (trans < 0.03) break;
    }
    col = mix(col, col * trans + sum, fade * min(1.0, charge * 3.0));
  }
  col += vec3(1.0, 0.72, 0.4) * exp(-burst * 9.0) * step(0.001, burst) * 0.9;
  return col;
}

// ---- Stone Rampart: ray-traced slabs with real perspective, behind the person ----
float slabStart(int i) { return 0.35 + abs(float(i) - 3.0) * 0.2; }
float rock(vec3 p) {
  float ridge = 1.0 - abs(2.0 * fbm3(p * 1.7) - 0.96);
  return fbm3(p * 6.0) * 0.6 + ridge * 0.5 - smoothstep(0.93, 1.0, ridge) * 0.55;
}
vec3 stone(vec2 uv, vec2 p) {
  float jolt = 0.0;
  for (int i = 0; i < 4; i++) { float s = uT - slabStart(i) - 0.35; if (s > 0.0) jolt += exp(-s * 6.0); }
  float tremble = smoothstep(0.0, 0.3, uT) * (1.0 - smoothstep(1.2, 1.7, uT)) * 0.25;
  vec2 shake = (vec2(noise(vec3(uT * 31.0, 1, 0)), noise(vec3(uT * 31.0, 7, 3))) - 0.5) * 0.03 * (jolt + tremble);
  uv += shake; p += shake;
  vec3 back = cam(uv), col = back;
  float who = person(uv);
  if (!uHasMask) who = smoothstep(0.42, 0.30, length((uv - vec2(0.5, 0.35)) * vec2(1.0, 0.75)));
  float leave = smoothstep(uLen - 0.8, uLen, uT);

  vec3 ro = vec3(0, 1.0, -3.4), rd = normalize(vec3(p - vec2(ASPECT * 0.5, 0.42), 1.05));
  vec3 L = normalize(vec3(-0.55, 0.75, -0.6));

  if (rd.y < -0.02) {                                          // cracks race over the ground
    vec3 g = ro + rd * (-ro.y / rd.y);
    float reach = smoothstep(0.0, 1.0, uT) * 4.5 * (1.0 - leave);
    vec2 w = g.xz + 0.35 * vec2(noise(g * 2.0), noise(g * 2.0 + 5.0));
    vec2 cell = floor(w * 1.3); float d1 = 9.0, d2 = 9.0;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
      vec2 o = cell + vec2(x, y); float d = length(w * 1.3 - o - vec2(h21(o), h21(o + 7.7)));
      if (d < d1) { d2 = d1; d1 = d; } else d2 = min(d2, d);
    }
    float open = smoothstep(reach, reach - 1.2, length(g.xz - vec2(0, 0.8)));
    col *= 1.0 - 0.88 * open * (1.0 - smoothstep(0.02, 0.075, d2 - d1));
    col += vec3(0.13, 0.11, 0.09) * open * smoothstep(0.06, 0.09, d2 - d1) * smoothstep(0.15, 0.09, d2 - d1);
  }

  float best = 1e5; vec3 hit, nor; float id = 0.0, rise = 0.0;
  for (int i = 0; i < 7; i++) {
    float f = float(i), k = clamp((uT - slabStart(i)) / 0.4, 0.0, 1.0);
    k = 1.0 - pow(1.0 - k, 3.0);
    float tall = 2.35 + 0.55 * h11(f + 3.0) - 0.12 * abs(f - 3.0);
    vec3 b = vec3(0.47, tall * 0.5, 0.34);
    vec3 o = vec3((f - 3.0) * 0.93, tall * 0.5 - tall * (1.0 - k) - tall * leave * leave, 1.25 + 0.35 * (h11(f + 9.0) - 0.5));
    vec3 r = ro - o, m = 1.0 / rd, n = m * r, e = abs(m) * b, t1 = -n - e, t2 = -n + e;
    float tn = max(max(t1.x, t1.y), t1.z), tf = min(min(t2.x, t2.y), t2.z);
    if (k > 0.0 && tn < tf && tn > 0.0 && tn < best && ro.y + rd.y * tn > 0.0) {
      best = tn; hit = r + rd * tn; id = f; rise = k;
      nor = -sign(rd) * step(t1.yzx, t1.xyz) * step(t1.zxy, t1.xyz);
    }
  }
  if (best < 1e4) {
    vec3 q = hit + id * 13.1; float e = 0.025, r0 = rock(q);
    vec3 grad = vec3(rock(q + vec3(e,0,0)), rock(q + vec3(0,e,0)), rock(q + vec3(0,0,e))) - r0;
    vec3 n = normalize(nor - (grad - nor * dot(grad, nor)) / e * 0.13);
    float world = ro.y + rd.y * best;
    float strata = 0.85 + 0.15 * noise(vec3(q.x * 0.5, q.y * 9.0, 1.0));
    vec3 base = mix(vec3(0.20, 0.175, 0.15), vec3(0.52, 0.46, 0.39), clamp(r0 * 1.25, 0.0, 1.0)) * strata;
    float room = 0.55 + luma(textureLod(uCam, vec2(0.5, 0.8), 6.0).rgb) * 0.8; // match the room's brightness
    float ao = mix(0.35, 1.0, smoothstep(0.0, 0.7, world)) * mix(0.45, 1.0, smoothstep(0.47, 0.40, abs(hit.x)));
    vec3 lit = base * (0.32 + 1.25 * max(dot(n, L), 0.0) + 0.18 * max(n.y, 0.0)) * ao * room;
    float shadow = uHasMask ? smoothstep(0.1, 0.9, textureLod(uMask, uv + vec2(-0.035, 0.03), 3.0).r) : 0.0;
    col = lit * (1.0 - 0.5 * shadow);
  }
  col = mix(col, back * (1.0 - 0.12 * smoothstep(0.3, 1.0, uT) * (1.0 - leave)), who);

  float puff = smoothstep(0.2, 0.7, uT) * exp(-max(uT - 1.4, 0.0) * 0.75) + smoothstep(uLen - 0.9, uLen - 0.4, uT) * 0.8;
  puff *= 1.0 - smoothstep(uLen - 0.25, uLen, uT);
  float dust = fbm(vec3(p.x * 2.6, p.y * 3.4 - uT * 0.45, uT * 0.35)), lump = fbm(vec3(p.x * 2.6 - 0.12, p.y * 3.4 - uT * 0.45 + 0.12, uT * 0.35));
  float a = smoothstep(0.34, 0.78, dust + 0.42 - p.y * 0.85) * puff * mix(0.92, 0.5, who);
  return mix(col, vec3(0.60, 0.52, 0.42) * (0.75 + (dust - lump) * 2.4), clamp(a, 0.0, 0.9));
}

// ---- Storm Fang: branching bolts that re-form about 20 times a second ----
float bolt(vec2 p, vec2 a, vec2 b, float seed, float rough) {
  vec2 ab = b - a; float len = max(length(ab), 1e-3); vec2 dir = ab / len;
  float h = clamp(dot(p - a, dir) / len, 0.0, 1.0);
  float side = dot(p - a, vec2(-dir.y, dir.x));
  float bow = sin(h * 3.14159);
  float off = (noise(vec3(h * 5.0, seed, 0)) - 0.5) * 0.55 + (noise(vec3(h * 17.0, seed, 4)) - 0.5) * 0.25 + (noise(vec3(h * 47.0, seed, 8)) - 0.5) * 0.10;
  float d = length(vec2(side - off * len * rough * bow, max(0.0, length(p - a - dir * h * len) - abs(side))));
  return 0.0022 / (d + 0.0014);
}
vec3 storm(vec2 uv, vec2 p) {
  float on = smoothstep(0.0, 0.45, uT) * (1.0 - smoothstep(uLen - 0.5, uLen, uT));
  float beat = floor(uT * 20.0), flick = 0.6 + 0.8 * h11(beat);
  float reach = (0.16 + uSize * 1.1) * (0.4 + 0.6 * smoothstep(0.2, 1.2, uT));
  float dc = length(p - uHand), e = 0.0;

  for (int i = 0; i < 9; i++) {
    float s = float(i) + beat * 17.0, ang = 6.2831 * (float(i) + h11(s)) / 9.0;
    vec2 tip = uHand + vec2(cos(ang), sin(ang)) * reach * (0.6 + 0.9 * h11(s + 2.0));
    e += bolt(p, uHand, tip, s, 0.9) * (0.5 + 0.7 * h11(s + 5.0));
    if (i < 5) {                                               // forks
      vec2 mid = mix(uHand, tip, 0.55), t2 = mid + (vec2(h11(s + 7.0), h11(s + 8.0)) - 0.5) * reach * 1.3;
      e += bolt(p, mid, t2, s + 3.0, 0.9) * 0.4;
    }
  }
  for (int i = 0; i < 2; i++) {                                // long strikes across the room
    float s = floor(uT * 7.0) + float(i) * 31.0;
    if (h11(s) > 0.55) e += bolt(p, uHand, vec2(h11(s + 1.0) * ASPECT, h11(s + 2.0) > 0.4 ? 1.05 : -0.05), beat + s, 0.6) * 1.1;
  }
  for (int h = 0; h < uHands; h++) for (int f = 0; f < 5; f++) { // arcs crawl over the tracked fingers
    vec2 tip = uPoints[h * 21 + 4 + f * 4], root = uPoints[h * 21 + (f == 0 ? 1 : 1 + f * 4)];
    float s = beat + float(h * 5 + f) * 3.7;
    if (min(distance(p, tip), distance(p, root)) < 0.35) e += bolt(p, root, tip, s, 0.55) * step(0.25, h11(s)) * 0.6;
    if (uHands == 2 && h == 0 && h11(s + 1.0) > 0.45) e += bolt(p, tip, uPoints[21 + 4 + f * 4], s + 9.0, 0.8) * 0.5;
  }

  vec2 bend = normalize(p - uHand + 1e-4) * (noise(vec3(p * 30.0, uT * 12.0)) - 0.5) * 0.02 * on * exp(-dc * 7.0);
  vec3 col = cam(uv + bend);
  col = col * mix(1.0, 0.42, on) + col * vec3(0.30, 0.62, 1.5) * on * flick * 1.7 / (1.0 + pow(dc / 0.24, 2.0));
  float core = exp(-pow(dc / (0.035 + uSize * 0.16), 2.0)) * (0.7 + 0.6 * noise(vec3(p * 24.0, uT * 18.0)));
  float haze = exp(-dc * 5.5) * fbm(vec3(p * 7.0, uT * 3.0)) * 0.75;
  e *= on;
  return col + vec3(0.16, 0.46, 1.25) * (e * 0.75 + (haze + core) * on * flick) + vec3(0.85, 0.95, 1.0) * (pow(min(e, 3.0), 2.0) * 0.32 + core * on * 0.8);
}

// ---- Shadow Clone: live copies of the segmented person, hidden and revealed by smoke ----
float cloneIn(int i) { return 0.45 + float(i) * 0.28; }
float cloneOut(int i) { return uLen - 1.35 + float(i) * 0.14; }
vec4 smoke(vec2 p, vec2 c, float age, float seed, float size) {
  if (age < 0.0 || age > 1.5) return vec4(0);
  float R = size * (0.45 + 0.75 * (1.0 - exp(-age * 5.0)));
  vec2 q = (p - c - vec2(0, age * 0.05)) / R; q.y *= 0.72;
  if (dot(q, q) > 2.6) return vec4(0);
  vec3 s = vec3(q * 1.9 * (1.0 - age * 0.12), seed + age * 0.55);
  float n = fbm(s), d = 1.0 - length(q) + (n - 0.46) * 1.7 + 0.45 - age * 0.75;
  float shade = clamp(0.80 + (n - fbm(s + vec3(-0.16, 0.2, 0.05))) * 1.9, 0.5, 1.06);
  return vec4(vec3(0.97, 0.98, 1.0) * shade, smoothstep(0.0, 0.42, d) * (1.0 - smoothstep(0.7, 1.5, age)));
}
vec3 clones(vec2 uv, vec2 p) {
  const float OFFSET[4] = float[4](-0.40, 0.40, -0.23, 0.23);
  const float SCALE[4] = float[4](0.74, 0.74, 0.88, 0.88);
  vec3 back = cam(uv), col = back;
  float who = person(uv);
  for (int i = 0; i < 4; i++) {                                // far pair first
    float s = SCALE[i], x0 = uPersonX + OFFSET[i], flip = (i == 0 || i == 3) ? -1.0 : 1.0;
    vec2 from = vec2(uPersonX + (uv.x - x0) / s * flip, uv.y / s);
    if (uT > cloneIn(i) + 0.2 && uT < cloneOut(i) + 0.2) {
      float a = person(from);
      float near = uHasMask ? smoothstep(0.0, 1.0, textureLod(uMask, from + vec2(0.03, 0.02), 3.0).r) : 0.0;
      col = mix(col * (1.0 - 0.32 * near * step(0.0, from.x) * step(from.x, 1.0)), cam(from) * mix(0.84, 0.95, (s - 0.74) / 0.14), a);
    }
    vec2 c = vec2(x0 * ASPECT, 0.44 * s);
    vec4 a = smoke(p, c, uT - cloneIn(i), float(i) * 7.0, 0.42 * s), b = smoke(p, c, uT - cloneOut(i), float(i) * 7.0 + 40.0, 0.42 * s);
    col = mix(mix(col, a.rgb, a.a), b.rgb, b.a);
  }
  col = mix(col, back, who);
  vec4 f = smoke(p, vec2(uPersonX * ASPECT, 0.08), uT, 90.0, 0.42);
  return mix(col, f.rgb, f.a * 0.8);
}

void main() {
  vec2 p = vec2(vUv.x * ASPECT, vUv.y);
  vec3 c = uFx == 1 ? ember(vUv, p) : uFx == 2 ? stone(vUv, p) : uFx == 3 ? storm(vUv, p) : uFx == 4 ? clones(vUv, p) : cam(vUv);
  if (uFx > 0) c = mix(c, 1.0 - exp(-c * 1.35), smoothstep(0.75, 1.6, max(c.r, max(c.g, c.b)))); // soft highlight roll-off
  outColor = vec4(c, 1.0);
}`;

// Particles have no stored state: position is a pure function of particle number and time.
export const PARTICLE_VERTEX = `${COMMON}
uniform float uHeight;
out vec4 vColor;
flat out float vRock;
flat out float vSpin;
void main() {
  float id = float(gl_VertexID), a = h11(id + 1.0), b = h11(id + 2.3), c = h11(id + 4.7), d = h11(id + 8.1);
  vec2 p = vec2(-9.0); float size = 0.0; vec4 col = vec4(0); vRock = 0.0; vSpin = (a - 0.5) * 14.0 * uT + b * 6.0;
  if (uFx == 1) {
    if (id < 260.0) {                                          // embers rising from the flame
      float life = 0.5 + 0.8 * a, t = mod(uT + b * life, life), k = t / life;
      p = uHand + vec2((c - 0.5) * 0.16 + sin(t * 9.0 + d * 6.0) * 0.02, t * (0.22 + 0.35 * d));
      size = 0.005 * (1.0 - k); col = vec4(1.0, 0.5, 0.14, 0) * (1.0 - k) * smoothstep(0.1, 0.8, uT) * step(uT, 1.6) * 1.6;
    } else {                                                   // sparks thrown by the burst
      float t = uT - 1.6, life = 0.7 + 1.5 * a;
      if (t > 0.0 && t < life) {
        float ang = b * 6.2831, v = 1.6 * sqrt(c) * d + 0.02;
        p = mix(uHand, vec2(ASPECT * 0.5, 0.56), 0.8) + vec2(cos(ang), sin(ang)) * v * (1.0 - exp(-t * 2.2)) / 2.2 * 1.7 + vec2(0, 0.10 * t - 0.32 * t * t);
        size = 0.0075 * (1.0 - t / life) * (0.4 + d); col = mix(vec4(1.0, 0.86, 0.5, 0), vec4(1.0, 0.28, 0.05, 0), t / life) * (1.0 - t / life) * 2.0;
      }
    }
  } else if (uFx == 2) {                                       // stones thrown up as each slab breaks through
    float slab = floor(a * 7.0), t = uT - (0.35 + abs(slab - 3.0) * 0.2) - 0.12 * b, life = 0.9 + 0.6 * c;
    if (t > 0.0 && t < life) {
      p = vec2(ASPECT * 0.5 + (slab - 3.0 + (b - 0.5)) * 0.21 + (d - 0.5) * 0.55 * t, 0.07 + (0.65 + 0.75 * c) * t - 1.25 * t * t);
      size = 0.004 + 0.021 * d * d * d; float g = 0.20 + 0.26 * b;
      col = vec4(vec3(1.0, 0.9, 0.78) * g, 1.0); vRock = 1.0;
    }
  } else if (uFx == 3) {
    float life = 0.18 + 0.4 * a, n = floor((uT + b * life) / life), t = mod(uT + b * life, life), ang = h11(id + n * 3.1) * 6.2831;
    p = uHand + vec2(cos(ang), sin(ang)) * (0.04 + t * (0.4 + 1.1 * h11(id + n))) - vec2(0, t * t * 0.5);
    size = 0.0042 * (1.0 - t / life); col = vec4(0.55, 0.8, 1.0, 0) * 1.7 * smoothstep(0.2, 0.7, uT) * step(uT, uLen - 0.35) * step(c, 0.6);
  }
  vColor = col;
  gl_PointSize = max(size * uHeight * 2.0, 0.0);
  gl_Position = vec4(p.x / ASPECT * 2.0 - 1.0, p.y * 2.0 - 1.0, 0.0, 1.0);
}`;

export const PARTICLE_FRAGMENT = `#version 300 es
precision highp float;
in vec4 vColor; flat in float vRock; flat in float vSpin;
out vec4 outColor;
void main() {
  vec2 q = gl_PointCoord * 2.0 - 1.0;
  if (vRock > 0.5) {
    q = mat2(cos(vSpin), -sin(vSpin), sin(vSpin), cos(vSpin)) * q;
    float edge = max(max(abs(q.x) * 1.25, abs(q.y) * 1.6), abs(q.x * 0.8 + q.y * 0.9));
    if (edge > 0.8) discard;
    outColor = vec4(vColor.rgb * (0.65 + 0.7 * step(q.x * 0.7, q.y)), 1.0);
  } else {
    outColor = vColor * exp(-dot(q, q) * 4.0);                 // alpha 0: adds light
  }
}`;

import * as THREE from 'three';

/**
 * One shader family for everything. Per-structure state lives in two small textures indexed by
 * the part id stored in position.w, so hiding / ghosting / recolouring / exploding thousands of
 * structures never touches vertex buffers and costs one tiny texture upload.
 *
 *   uState   RGBA8   rgb = colour, a = opacity (0 hidden, 255 opaque, else ghost)
 *   uCenters RGBA32F xyz = part centre (for explode), w = selected flag
 *
 * Each system gets a tissue "MAT" so the look follows anatomy illustration conventions:
 * striated red muscle with pale glossy tendons, ivory bone, glossy vessels and organs,
 * textured skin with soft subsurface light, fur for animals.
 */
export interface SharedUniforms {
  uState: { value: THREE.DataTexture };
  uCenters: { value: THREE.DataTexture };
  uStateWidth: { value: number };
  uLo: { value: THREE.Vector3 };
  uScale: { value: number };
  uMuscle: { value: number };
  uExplode: { value: number };
  uCenter: { value: THREE.Vector3 };
  uClip: { value: THREE.Vector4 };
  uClipOn: { value: number };
  uHover: { value: number };
  uSelColor: { value: THREE.Color };
  uTime: { value: number };
  uLightDir: { value: THREE.Vector3 };
  uFillDir: { value: THREE.Vector3 };
  /** per segment: rotation quaternion, dual part (dual-quaternion skinning) */
  uBones: { value: THREE.Vector4[] };
  /** pose correctives: texture, its width, and per global dof (sample lo, sample hi, fraction) */
  uCorr: { value: THREE.Texture };
  uCorrW: { value: number };
  uDofs: { value: THREE.Vector4[] };
  /** per spine level (pelvis .. head): rotation quaternion, dual part */
  uSpine: { value: THREE.Vector4[] };
}

export const MAX_DOFS = 32;

export const MAX_SEGMENTS = 24;

/** levels along the spine: 0 = pelvis ... 25 = head (see pipeline/spine.py) */
export const SPINE_LEVELS = 26;

export const MAT = {
  generic: 0,
  muscle: 1,
  bone: 2,
  skin: 3,
  vessel: 4,
  nerve: 5,
  organ: 6,
  connective: 7,
  fur: 8,
} as const;

export function matForSystem(id: string, animal: boolean): number {
  switch (id) {
    case 'muscular':
      return MAT.muscle;
    case 'skeletal':
      return MAT.bone;
    case 'integumentary':
      return animal ? MAT.fur : MAT.skin;
    case 'arterial':
    case 'venous':
    case 'lymphatic':
      return MAT.vessel;
    case 'nervous':
      return MAT.nerve;
    case 'connective':
      return MAT.connective;
    case 'cardiac':
    case 'digestive':
    case 'respiratory':
    case 'urinary':
    case 'reproductive':
    case 'endocrine':
    case 'sensory':
    case 'pregnancy':
      return MAT.organ;
    default:
      return MAT.generic;
  }
}

const VERT = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
uniform mat4 modelMatrix;
uniform mat4 viewMatrix;
uniform mat4 projectionMatrix;
uniform sampler2D uState;
uniform sampler2D uCenters;
uniform int uStateWidth;
uniform vec3 uLo;
uniform float uScale;
uniform float uMuscle;
uniform float uDeltaScale;
uniform float uDeltaScaleNeg;
uniform float uExplode;
uniform vec3 uCenter;
uniform float uHover;
uniform float uShell;
in vec4 position;
in vec4 normal;
#ifdef HAS_CORR
in uint corr;
uniform sampler2D uCorr;
uniform int uCorrW;
uniform vec4 uDofs[${MAX_DOFS}];
vec4 corrAt(uint i) { return texelFetch(uCorr, ivec2(int(i % uint(uCorrW)), int(i / uint(uCorrW))), 0); }
#endif
#ifdef HAS_SKIN
in vec4 skin;
in vec4 skinw;
uniform vec4 uBones[${MAX_SEGMENTS * 2}];
#ifdef HAS_SPINE
// the trunk's transform at this vertex's level along the spine (see pipeline/spine.py)
in float spine;
uniform vec4 uSpine[${SPINE_LEVELS * 2}];
void spineDQ(float s, out vec4 r, out vec4 d) {
  s /= SPINE_SCALE;
  int k = clamp(int(floor(s)), 0, ${SPINE_LEVELS - 1});
  int k1 = min(k + 1, ${SPINE_LEVELS - 1});
  float f = clamp(s - float(k), 0.0, 1.0);
  vec4 ra = uSpine[2 * k], rb = uSpine[2 * k1];
  float sg = dot(ra, rb) < 0.0 ? -1.0 : 1.0;
  r = mix(ra, rb * sg, f);
  d = mix(uSpine[2 * k + 1], uSpine[2 * k1 + 1] * sg, f);
  float l = length(r);
  r /= l; d /= l;
}
#endif
vec3 dqPoint(vec4 r, vec4 d, vec3 p) {
  return p + 2.0 * cross(r.xyz, cross(r.xyz, p) + r.w * p) + 2.0 * (r.w * d.xyz - d.w * r.xyz + cross(r.xyz, d.xyz));
}
#endif
#ifdef HAS_COR
in vec4 cor;
uniform float uCorScale;
#endif
#ifdef HAS_DELTA
in vec4 delta;
in vec4 dnormal;
#endif
#ifdef HAS_DNEG
in vec4 dneg;
#endif
#ifdef HAS_UV
in vec2 uv;
out vec2 vUv;
#endif
#ifdef HAS_FIBER
in vec4 fiber;
out vec4 vFiber;
#endif
out vec3 vWorld;
out vec3 vObj;
out vec3 vNormal;
flat out vec4 vState;
flat out float vSel;
flat out float vHover;
flat out float vId;

void main() {
  int id = int(position.w + 0.5);
  ivec2 tc = ivec2(id % uStateWidth, id / uStateWidth);
  vec4 st = texelFetch(uState, tc, 0);
#if PASS == 0 || PASS == 2
  // opaque & picking passes: skip hidden and ghosted parts (clicks go through ghosts)
  if (st.a < 0.996) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
#elif PASS == 1
  if (st.a >= 0.996 || st.a < 0.002) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; } // ghosts only
#endif
  vec4 ce = texelFetch(uCenters, tc, 0);
  vec3 p = uLo + position.xyz * uScale;
  vec3 p0 = p;
  vec3 n = normal.xyz;
  vObj = p;
#ifdef HAS_DELTA
  float m = uMuscle;
#ifdef HAS_DNEG
  if (m < 0.0) p += dneg.xyz * (uDeltaScaleNeg * -m);
  else p += delta.xyz * (uDeltaScale * m);
#else
  p += delta.xyz * (uDeltaScale * m);
#endif
  n = normalize(mix(n, dnormal.xyz, clamp(m, 0.0, 1.0)));
#endif
#ifdef HAS_CORR
  if (corr > 0u) {
    // baked soft-tissue shape for the current joint angles (rest space, before skinning)
    int nb = int(corrAt(corr).x + 0.5);
    uint ptr = corr + 1u;
    for (int b = 0; b < 4; b++) {
      if (b >= nb) break;
      vec4 hd = corrAt(ptr);
      vec4 st = uDofs[int(hd.x + 0.5)];
      int lo = int(st.x + 0.5), hi = int(st.y + 0.5);
      vec3 dl = lo > 0 ? corrAt(ptr + uint(lo)).xyz : vec3(0.0);
      vec3 dh = hi > 0 ? corrAt(ptr + uint(hi)).xyz : vec3(0.0);
      p += mix(dl, dh, st.z);
      ptr += 1u + uint(hd.y + 0.5);
    }
  }
#endif
#ifdef HAS_FIBER
  vec3 fdir = fiber.xyz;
#endif
#ifdef HAS_SKIN
  {
    // up to 4 segments. Rotation: normalised blend of the sign-aligned quaternions. Position:
    // centre-of-rotation skinning (Le & Hodgins 2016) -- the vertex turns about its centre c, and
    // c follows the linear blend of the segment transforms (a muscle belly crossing a joint
    // stretches between its ends instead of swinging round the joint); without centres,
    // dual-quaternion skinning.
    ivec4 b = ivec4(skin + 0.5);
    vec4 r0 = uBones[2 * b.x];
#ifdef HAS_SPINE
    vec4 sr, sd;
    spineDQ(spine, sr, sd);
    if (b.x == 0) r0 = sr;
#endif
    vec4 r = vec4(0.0), d = vec4(0.0);
#ifdef HAS_COR
    vec3 c = p0 + cor.xyz * uCorScale;
    vec3 lc = vec3(0.0);
#endif
    for (int i = 0; i < 4; i++) {
      float wi = skinw[i];
      if (wi <= 0.0) continue;
      vec4 ri = uBones[2 * b[i]], di = uBones[2 * b[i] + 1];
#ifdef HAS_SPINE
      if (b[i] == 0) { ri = sr; di = sd; }
#endif
      float sg = dot(r0, ri) < 0.0 ? -1.0 : 1.0;
      r += (wi * sg) * ri;
      d += (wi * sg) * di;
#ifdef HAS_COR
      lc += wi * dqPoint(ri, di, c);
#endif
    }
    float l = length(r);
    r /= l; d /= l;
#ifdef HAS_COR
    p = lc + (dqPoint(r, vec4(0.0), p - c));
#else
    p = dqPoint(r, d, p);
#endif
    n += 2.0 * cross(r.xyz, cross(r.xyz, n) + r.w * n);
#ifdef HAS_FIBER
    fdir += 2.0 * cross(r.xyz, cross(r.xyz, fdir) + r.w * fdir);
#endif
  }
#endif
#if MAT == 8
  p += normalize(n) * uShell;          // fur shells
#endif
  p += (ce.xyz - uCenter) * uExplode;
  vec4 w = modelMatrix * vec4(p, 1.0);
  vWorld = w.xyz;
  vNormal = normalize(mat3(modelMatrix) * n);
#ifdef HAS_UV
  vUv = uv;
#endif
#ifdef HAS_FIBER
  vFiber = vec4(mat3(modelMatrix) * fdir, fiber.w);
#endif
  vState = st;
  vSel = ce.w;
  vHover = abs(float(id) - uHover) < 0.5 ? 1.0 : 0.0;
  vId = float(id);
  gl_Position = projectionMatrix * viewMatrix * w;
#if MAT == 3
  // the skin is an outer layer fitted around the anatomy: win the depth test against anything
  // within a couple of centimetres under (or poking through) it, without moving it on screen
  {
    vec4 vp = viewMatrix * w;
    // (constant, so the post-process ambient occlusion sees a consistent surface)
    float bias = 0.025;
    vec4 cp = projectionMatrix * vec4(vp.xyz * (1.0 - bias / max(length(vp.xyz), 0.05)), 1.0);
    gl_Position.z = cp.z / cp.w * gl_Position.w;
  }
#endif
}
`;

const FRAG = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
uniform vec3 cameraPosition;
uniform vec4 uClip;
uniform float uClipOn;
uniform vec3 uSelColor;
uniform float uTime;
uniform vec3 uLightDir;
uniform vec3 uFillDir;
uniform float uShellK;
#ifdef HAS_UV
uniform sampler2D uTex;
in vec2 vUv;
#endif
#ifdef HAS_FIBER
in vec4 vFiber;
#endif
in vec3 vWorld;
in vec3 vObj;
in vec3 vNormal;
flat in vec4 vState;
flat in float vSel;
flat in float vHover;
flat in float vId;
layout(location = 0) out vec4 fragColor;
#if PASS != 2
// second render target (only bound by the post pass): part id for atlas-style outlines between
// structures. Ignored when drawing straight to the canvas.
layout(location = 1) out vec4 fragId;
#endif

vec3 toLinear(vec3 c) { return pow(c, vec3(2.2)); }
// ACES-like filmic curve (Narkowicz), then sRGB
vec3 tonemap(vec3 x) {
  x *= 1.0;
  x = clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
  return pow(x, vec3(1.0 / 2.2));
}

float hash(vec3 p) {
  p = fract(p * 0.3183099 + 0.1);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float vnoise(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float fbm(vec3 x) {
  return 0.55 * vnoise(x) + 0.30 * vnoise(x * 2.03 + 7.1) + 0.15 * vnoise(x * 4.1 + 3.3);
}

void main() {
  if (uClipOn > 0.5 && dot(vWorld, uClip.xyz) > uClip.w) discard;
#if PASS == 2
  // picking: encode id + 1 in rgb (24 bits)
  float v = vId + 1.0;
  fragColor = vec4(mod(v, 256.0), mod(floor(v / 256.0), 256.0), floor(v / 65536.0), 255.0) / 255.0;
  return;
#else
  vec3 V = normalize(cameraPosition - vWorld);
  vec3 Ng = normalize(vNormal);
  bool back = !gl_FrontFacing;
  if (back) Ng = -Ng;
  vec3 N = Ng;
  // NB: the state texture is filled through THREE.Color, which already converts the manifest's
  // sRGB hex to linear, so vState.rgb is linear: do not linearise again (that was the source of
  // the over-saturated "dark crimson" look).
  vec3 part = vState.rgb;
  vec3 base = part;
  float specK = 0.04, shin = 12.0, wrap = 0.5, sheen = 0.0, rimK = 0.10;
  vec3 scatter = vec3(0.0);
  vec3 shadowTint = vec3(1.0);   // colour of the lit->shadow transition (illustration "warm shadows")
  float alphaFur = 1.0;

  // ---- surface curvature from screen-space derivatives (cheap cavity / convexity cue) ----
  vec3 dPx = dFdx(vWorld), dPy = dFdy(vWorld);
  vec3 dNx = dFdx(Ng), dNy = dFdy(Ng);
  float curv = (dot(dNx, dPx) / max(dot(dPx, dPx), 1e-12) + dot(dNy, dPy) / max(dot(dPy, dPy), 1e-12)) * 0.5;
  // curv > 0 convex, < 0 concave (1/m). Normalise by a typical muscle radius (~3 cm).
  float convex = clamp(curv * 0.03, -1.0, 1.0);

#if MAT == 1
  // ---- muscle: Netter brick/salmon red, matte, subtle fibre striation along the long axis ----
  vec3 pal = toLinear(vec3(0.710, 0.322, 0.247));          // #b5523f
  float d = distance(sqrt(part), sqrt(pal));
  float keep = mix(0.35, 0.9, smoothstep(0.22, 0.5, d)); // user recolours / pale parts read through
  base = mix(pal, part, keep);
  // pale, unsaturated parts of the muscular system are tendons / aponeuroses
  float mx = max(part.r, max(part.g, part.b)), mn = min(part.r, min(part.g, part.b));
  float tendon = smoothstep(0.35, 0.6, mn / max(mx, 1e-4)) * smoothstep(0.15, 0.35, mx);
  vec3 fd = vec3(0.0, 1.0, 0.0);
#ifdef HAS_FIBER
  fd = vFiber.xyz;
  tendon = max(tendon, clamp(vFiber.w, 0.0, 1.0));
#else
  // long axis ~ direction of least curvature: the normal turns around the long axis, so the
  // dominant normal derivative points across the fibres. Falls back to world-up on flat areas.
  vec3 dn = dNx + sign(dot(dNx, dNy) + 1e-9) * dNy;
  float dl = length(dn) / max(length(dPx) + length(dPy), 1e-9);
  vec3 across = dn - Ng * dot(dn, Ng);
  vec3 axis = cross(Ng, normalize(across + 1e-9));
  fd = normalize(mix(fd, axis * sign(dot(axis, fd) + 1e-6), smoothstep(8.0, 30.0, dl)));
#endif
  vec3 T = fd - N * dot(fd, N);
  T = dot(T, T) > 1e-6 ? normalize(T) : normalize(cross(N, vec3(0.3, 0.9, 0.1)));
  vec3 B = cross(N, T);
  float sB = dot(vObj, B), sT = dot(vObj, T), sN = dot(vObj, N);
  float s0 = fbm(vec3(sB * 520.0, sT * 18.0, sN * 520.0));
  float bundles = vnoise(vec3(sB * 110.0, sT * 5.0, sN * 110.0));
  N = normalize(N + B * (s0 - 0.5) * 0.25 + B * (bundles - 0.5) * 0.12);
  float str = 0.84 + 0.26 * s0 + 0.10 * (bundles - 0.5);
  vec3 tcol = toLinear(vec3(0.902, 0.886, 0.847));         // #e6e2d8
  base = mix(base * str, mix(tcol, part, 0.25) * (0.96 + 0.06 * s0), tendon);
  specK = mix(0.035, 0.22, tendon);
  shin = mix(10.0, 40.0, tendon);
  wrap = 0.3;
  sheen = mix(0.05, 0.10, tendon);
  scatter = vec3(0.30, 0.07, 0.04) * (1.0 - tendon);
  shadowTint = mix(vec3(1.0, 1.12, 1.15), vec3(1.0), tendon); // grooves go deep brick (#7a2a22)
#elif MAT == 2
  // ---- bone: warm ivory with soft mottling ----
  vec3 pal = toLinear(vec3(0.910, 0.863, 0.753));          // #e8dcc0
  float d = distance(sqrt(part), sqrt(pal));
  base = mix(pal, part, mix(0.3, 0.9, smoothstep(0.15, 0.4, d)));
  float m1 = fbm(vObj * 140.0);
  float m2 = vnoise(vObj * 900.0);
  base *= (0.90 + 0.14 * m1 - 0.04 * m2) * 0.78;   // keep ivory below white so shading reads
  N = normalize(N + (vec3(vnoise(vObj * 700.0), vnoise(vObj * 700.0 + 3.1), vnoise(vObj * 700.0 + 7.7)) - 0.5) * 0.06);
  base = pow(base, vec3(0.97, 1.0, 1.1));   // warm ivory, not grey-white
  specK = 0.05; shin = 14.0; wrap = 0.3;
  shadowTint = vec3(1.0, 1.05, 1.15);
#elif MAT == 3
  // ---- skin: texture + soft subsurface light ----
#ifdef HAS_UV
  bool textured = !(vUv.x > 0.99999 && vUv.y > 0.99999);
  if (textured) base = toLinear(texture(uTex, vUv).rgb) * part;
#endif
  float pores = vnoise(vObj * 2500.0);
  N = normalize(N + (vec3(pores, vnoise(vObj * 2500.0 + 5.0), vnoise(vObj * 2500.0 + 9.0)) - 0.5) * 0.04);
  specK = 0.05; shin = 18.0; wrap = 0.5; sheen = 0.08;
  scatter = vec3(0.50, 0.16, 0.09);
  shadowTint = vec3(1.0, 1.08, 1.12);
#elif MAT == 4
  // ---- vessels: Netter red arteries / blue veins (by hue of the part colour); others keep theirs ----
  vec3 art = toLinear(vec3(0.753, 0.224, 0.169));          // #c0392b
  vec3 ven = toLinear(vec3(0.180, 0.373, 0.659));          // #2e5fa8
  vec3 sp = sqrt(part);
  float isArt = step(sp.g, sp.r * 0.6) * step(sp.b, sp.r * 0.6);
  float isVen = step(sp.r, sp.b * 0.6);
  vec3 pal = isArt > 0.5 ? art : (isVen > 0.5 ? ven : part);
  base = mix(pal, part, 0.25);
  base *= 0.95 + 0.06 * vnoise(vObj * 400.0);
  specK = 0.16; shin = 36.0; wrap = 0.4;
#elif MAT == 5
  // ---- nerves: yellow with fascicles along the length ----
  vec3 pal = toLinear(vec3(0.910, 0.773, 0.278));          // #e8c547
  float d = distance(sqrt(part), sqrt(pal));
  base = mix(pal, part, mix(0.25, 0.9, smoothstep(0.2, 0.45, d)));
  float fs = vnoise(vObj * 900.0);
  base *= 0.88 + 0.18 * fs;
  specK = 0.10; shin = 30.0; wrap = 0.45;
  shadowTint = vec3(1.0, 1.05, 1.2);
#elif MAT == 6
  // ---- organs: own colours, slightly desaturated, soft wet sheen ----
  float l = dot(part, vec3(0.2126, 0.7152, 0.0722));
  base = mix(vec3(l), part, 0.82);
  base *= 0.93 + 0.10 * fbm(vObj * 180.0);
  specK = 0.12; shin = 30.0; wrap = 0.45;
  scatter = vec3(0.22, 0.06, 0.05);
  shadowTint = vec3(1.0, 1.06, 1.08);
#elif MAT == 7
  // ---- tendons / fascia / ligaments: pearly white-silver with a faint sheen ----
  vec3 pal = toLinear(vec3(0.902, 0.886, 0.847));          // #e6e2d8
  float d = distance(sqrt(part), sqrt(pal));
  base = mix(pal, part, mix(0.2, 0.9, smoothstep(0.2, 0.45, d)));
  float st = vnoise(vec3(vObj.x * 600.0, vObj.y * 60.0, vObj.z * 600.0));
  base *= (0.95 + 0.07 * st) * 0.8;
  specK = 0.20; shin = 40.0; wrap = 0.45; sheen = 0.12;
  shadowTint = vec3(1.05, 1.02, 1.0);
#elif MAT == 8
  // ---- fur: shells with strands; tabby-ish banding from low frequency noise ----
  float k = uShellK;                     // 0 = skin layer .. 1 = tips
  float strand = hash(floor(vObj * 1600.0));
  if (k > 0.0) {
    if (strand < k * 0.9 + 0.08) discard;
    alphaFur = 1.0;
  }
  base = part;                           // coat colour comes from the species (pipeline)
  float band = fbm(vObj * vec3(9.0, 14.0, 9.0));
#if COAT == 1
  // tabby: narrow dark mackerel stripes running down the flanks
  float stripes = smoothstep(0.55, 0.8, sin(dot(vObj, vec3(1.0, 0.25, 1.0)) * 230.0 + band * 9.0) * 0.5 + 0.5);
  base = mix(base, base * vec3(0.38, 0.33, 0.29), stripes * 0.6);
#elif COAT == 2
  // piebald patches (Holstein-like)
  float pat = fbm(vObj * vec3(3.2, 3.6, 3.2) + 7.0);
  base = mix(base, vec3(0.025, 0.022, 0.02), smoothstep(0.47, 0.53, pat));
#else
  // plain coat: gentle shading variation, darker along the back
  base *= 0.9 + 0.2 * band;
#endif
  base *= (0.8 + 0.4 * strand) * (0.6 + 0.4 * k);
  specK = 0.05; shin = 10.0; wrap = 0.5; rimK = 0.06;
#endif

  // ---- illustration lighting: soft wrapped key, cool fill, warm-tinted shadows ----
  vec3 L = normalize(uLightDir);
  vec3 F = normalize(uFillDir);
  float ndlRaw = dot(N, L);
  float ndl = clamp((ndlRaw + wrap) / (1.0 + wrap), 0.0, 1.0);
  ndl = ndl * ndl * (3.0 - 2.0 * ndl) * 0.6 + ndl * 0.4;    // soft, slightly painterly falloff
  float ndf = clamp((dot(N, F) + 0.5) / 1.5, 0.0, 1.0);
  float ndv = max(dot(N, V), 0.0);
  float hemi = 0.5 + 0.5 * N.y;
  // cavity: concave regions darker, convex crests slightly lifted
  float cavity = clamp(1.0 + 0.35 * min(convex, 0.0) + 0.06 * max(convex, 0.0), 0.6, 1.08);
  vec3 ambient = mix(vec3(0.14, 0.12, 0.12), vec3(0.27, 0.28, 0.30), hemi);
  // shadow tint: saturate/deepen colour where the key light falls off (Netter shadows are
  // a darker, richer version of the local colour, not grey)
  vec3 shade = mix(pow(base, shadowTint), base, ndl);
  vec3 H = normalize(L + V);
  float fres = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
  float spec = pow(max(dot(N, H), 0.0), shin) * specK * (shin + 8.0) / 32.0 * (0.7 + 1.2 * fres);
  vec3 col = shade * (ambient + ndl * vec3(1.0, 0.97, 0.93) * 1.0 + ndf * vec3(0.60, 0.65, 0.75) * 0.24) * cavity;
  // light bleeding through thin, soft tissue near the terminator
  col += base * scatter * clamp(1.0 - abs(ndlRaw) * 1.6, 0.0, 1.0) * 0.30;
  col += spec * vec3(1.0, 0.98, 0.95) * (ndlRaw > -0.1 ? 1.0 : 0.0);
  // broad soft highlight (desaturating toward a lighter tint, like a watercolour highlight)
  col += (vec3(dot(base, vec3(0.33))) * 0.6 + base * 0.4) * pow(max(dot(N, H), 0.0), 4.0) * sheen * 2.0;
  col += base * pow(1.0 - ndv, 3.0) * rimK;
  if (back) col = base * vec3(0.55, 0.45, 0.42) * 0.6;   // cut surface when clipping
  if (vSel > 0.5) {
    float pulse = 0.55 + 0.15 * sin(uTime * 4.0);
    col = mix(col, uSelColor * (0.6 + 0.6 * ndl), pulse);
  }
  if (vHover > 0.5) col = col * 1.25 + vec3(0.03);
  float a = alphaFur;
#if PASS == 1
  // x-ray ghost: more opaque at grazing angles
  a = vState.a * (0.25 + 0.75 * pow(1.0 - ndv, 2.0));
  if (vSel > 0.5) a = max(a, 0.6);
#endif
  fragColor = vec4(tonemap(col * 1.05), a);
  float idv = vId + 1.0;
  // id alpha tags the surface for the post pass: 255 = anatomy, 128 = skin / fur (light AO, no ink)
#if MAT == 3 || MAT == 8
  vec4 idc = vec4(mod(idv, 256.0), mod(floor(idv / 256.0), 256.0), floor(idv / 65536.0), 128.0) / 255.0;
#else
  vec4 idc = vec4(mod(idv, 256.0), mod(floor(idv / 256.0), 256.0), floor(idv / 65536.0), 255.0) / 255.0;
#endif
#if PASS == 1
  fragId = vec4(0.0);   // alpha 0: blending leaves the opaque id underneath untouched
#else
  fragId = idc;
#endif
#endif
}
`;

export interface MaterialOptions {
  mat: number;
  hasDelta: boolean;
  deltaScale: number;
  hasNeg?: boolean;
  deltaScaleNeg?: number;
  texture?: THREE.Texture | null;
  hasUv?: boolean;
  hasFiber?: boolean;
  hasSkin?: boolean;
  /** per-vertex spine levels (attribute "spine", scale * level) */
  spineScale?: number;
  corScale?: number;    // > 0: centre-of-rotation skinning (cor attribute)
  hasCorr?: boolean;
  shell?: number;      // fur shell offset (m)
  shellK?: number;     // fur shell index 0..1
  coat?: number;       // fur pattern: 0 plain, 1 tabby, 2 patches (see COAT)
}

export const COAT: Record<string, number> = { plain: 0, tabby: 1, patches: 2 };

export function makeMaterial(shared: SharedUniforms, pass: 0 | 1 | 2, o: MaterialOptions) {
  const defines: Record<string, number> = { PASS: pass, MAT: o.mat };
  if (o.hasDelta) defines.HAS_DELTA = 1;
  if (o.hasDelta && o.hasNeg) defines.HAS_DNEG = 1;
  if (o.hasUv) defines.HAS_UV = 1;
  if (o.hasFiber) defines.HAS_FIBER = 1;
  if (o.hasSkin) defines.HAS_SKIN = 1;
  if (o.hasSkin && o.spineScale) {
    defines.HAS_SPINE = 1;
    defines.SPINE_SCALE = o.spineScale.toFixed(1) as unknown as number;
  }
  if (o.hasSkin && (o.corScale ?? 0) > 0) defines.HAS_COR = 1;
  if (o.hasCorr) defines.HAS_CORR = 1;
  if (o.mat === MAT.fur) defines.COAT = o.coat ?? 0;
  const m = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: VERT,
    fragmentShader: FRAG,
    defines,
    uniforms: {
      ...shared,
      uDeltaScale: { value: o.deltaScale },
      uDeltaScaleNeg: { value: o.deltaScaleNeg ?? o.deltaScale },
      uCorScale: { value: o.corScale ?? 0 },
      uTex: { value: o.texture ?? null },
      uShell: { value: o.shell ?? 0 },
      uShellK: { value: o.shellK ?? 0 },
    },
    side: THREE.DoubleSide,
    transparent: pass === 1,
    depthWrite: pass !== 1,
    blending: pass === 2 ? THREE.NoBlending : THREE.NormalBlending,
  });
  return m;
}

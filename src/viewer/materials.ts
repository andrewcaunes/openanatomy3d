import * as THREE from 'three';

/**
 * One shader family for everything. Per-structure state lives in two small textures indexed by
 * the part id stored in position.w, so hiding / ghosting / recolouring / exploding thousands of
 * structures never touches vertex buffers and costs one tiny texture upload.
 *
 *   uState   RGBA8   rgb = colour, a = opacity (0 hidden, 255 opaque, else ghost)
 *   uCenters RGBA32F xyz = part centre (for explode), w = selected flag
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
uniform float uExplode;
uniform vec3 uCenter;
uniform float uHover;
in vec4 position;
in vec4 normal;
#ifdef HAS_DELTA
in vec4 delta;
in vec4 dnormal;
#endif
out vec3 vWorld;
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
  vec3 n = normal.xyz;
#ifdef HAS_DELTA
  p += delta.xyz * (uDeltaScale * uMuscle);
  n = normalize(mix(n, dnormal.xyz, clamp(uMuscle, 0.0, 1.0)));
#endif
  p += (ce.xyz - uCenter) * uExplode;
  vec4 w = modelMatrix * vec4(p, 1.0);
  vWorld = w.xyz;
  vNormal = normalize(mat3(modelMatrix) * n);
  vState = st;
  vSel = ce.w;
  vHover = abs(float(id) - uHover) < 0.5 ? 1.0 : 0.0;
  vId = float(id);
  gl_Position = projectionMatrix * viewMatrix * w;
}
`;

const FRAG = /* glsl */ `
precision highp float;
precision highp int;
uniform vec3 cameraPosition;
uniform vec4 uClip;
uniform float uClipOn;
uniform vec3 uSelColor;
uniform float uTime;
uniform vec3 uLightDir;
in vec3 vWorld;
in vec3 vNormal;
flat in vec4 vState;
flat in float vSel;
flat in float vHover;
flat in float vId;
out vec4 fragColor;

vec3 toSRGB(vec3 c) { return pow(c, vec3(1.0 / 2.2)); }
vec3 toLinear(vec3 c) { return pow(c, vec3(2.2)); }

void main() {
  if (uClipOn > 0.5 && dot(vWorld, uClip.xyz) > uClip.w) discard;
#if PASS == 2
  // picking: encode id + 1 in rgb (24 bits)
  float v = vId + 1.0;
  fragColor = vec4(mod(v, 256.0), mod(floor(v / 256.0), 256.0), floor(v / 65536.0), 255.0) / 255.0;
  return;
#else
  vec3 V = normalize(cameraPosition - vWorld);
  vec3 N = normalize(vNormal);
  bool back = !gl_FrontFacing;
  if (back) N = -N;
  vec3 base = toLinear(vState.rgb);
  // key light follows the camera a bit (headlight + offset), plus sky/ground fill
  vec3 L = normalize(uLightDir);
  float ndl = max(dot(N, L), 0.0);
  float ndv = max(dot(N, V), 0.0);
  float hemi = 0.5 + 0.5 * N.y;
  vec3 ambient = mix(vec3(0.20, 0.18, 0.17), vec3(0.42, 0.44, 0.48), hemi);
  vec3 H = normalize(L + V);
  float spec = pow(max(dot(N, H), 0.0), 40.0) * 0.18;
  float fill = max(dot(N, V), 0.0) * 0.35;
  vec3 col = base * (ambient + ndl * 0.85 + fill) + spec;
  // soft rim to separate overlapping structures
  col += base * pow(1.0 - ndv, 3.0) * 0.25;
  if (back) col = base * 0.35;               // cut surface when clipping
  if (vSel > 0.5) {
    float pulse = 0.55 + 0.15 * sin(uTime * 4.0);
    col = mix(col, uSelColor * (0.6 + 0.6 * ndl), pulse);
  }
  if (vHover > 0.5) col = col * 1.25 + vec3(0.03);
  float a = 1.0;
#if PASS == 1
  // x-ray ghost: more opaque at grazing angles
  a = vState.a * (0.25 + 0.75 * pow(1.0 - ndv, 2.0));
  if (vSel > 0.5) a = max(a, 0.6);
#endif
  fragColor = vec4(toSRGB(col), a);
#endif
}
`;

export function makeMaterial(shared: SharedUniforms, pass: 0 | 1 | 2, hasDelta: boolean, deltaScale: number) {
  const m = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: VERT,
    fragmentShader: FRAG,
    defines: { PASS: pass, ...(hasDelta ? { HAS_DELTA: 1 } : {}) },
    uniforms: { ...shared, uDeltaScale: { value: deltaScale } },
    side: THREE.DoubleSide,
    transparent: pass === 1,
    depthWrite: pass !== 1,
    blending: pass === 2 ? THREE.NoBlending : THREE.NormalBlending,
  });
  return m;
}

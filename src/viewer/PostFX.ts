import * as THREE from 'three';

/**
 * Illustration post pass: renders the scene into a multisampled target with a depth texture, then
 * composites it to the screen with
 *   - depth-only ambient occlusion ("unsharp-masked depth"): pixels lying below their surroundings
 *     (grooves between muscles, folds, cavities) get darker;
 *   - ink-like contour lines on depth discontinuities (silhouettes, overlapping structures) and on
 *     boundaries between different parts (from a part-id MRT output), like the dark outlines
 *     between muscles in an anatomy atlas.
 * Costs one full-screen pass of ~16 depth fetches; only runs when a frame is actually rendered.
 * The GPU picking pass never goes through here.
 */
export class PostFX {
  private target: THREE.WebGLRenderTarget;
  private quadScene = new THREE.Scene();
  private quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private mat: THREE.RawShaderMaterial;
  private size = new THREE.Vector2();
  /** AO strength 0..1 */
  aoStrength = 0.55;
  /** contour line strength 0..1 */
  lineStrength = 0.55;
  /** relative strength of lines between touching structures (vs. depth contours) */
  partLineStrength = 0.55;
  /** AO radius in world units (model metres) */
  aoRadius = 0.025;
  /** the graphics chip could not compile the pass: the viewer then draws without it */
  failed = false;

  constructor() {
    const depth = new THREE.DepthTexture(1, 1, THREE.UnsignedIntType);
    this.target = new THREE.WebGLRenderTarget(1, 1, {
      samples: 4,
      depthBuffer: true,
      depthTexture: depth,
      type: THREE.UnsignedByteType,
      colorSpace: THREE.NoColorSpace,
      count: 2, // [0] colour, [1] part id (written by the anatomy shaders' second output)
    });
    for (const t of this.target.textures) {
      t.minFilter = t.magFilter = THREE.NearestFilter;
      t.generateMipmaps = false;
    }
    this.mat = new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERT,
      fragmentShader: FRAG,
      uniforms: {
        tColor: { value: this.target.textures[0] },
        tId: { value: this.target.textures[1] },
        tDepth: { value: depth },
        uTexel: { value: new THREE.Vector2(1, 1) },
        uNearFar: { value: new THREE.Vector2(0.01, 100) },
        uProjScale: { value: 1 },
        uRadius: { value: this.aoRadius },
        uAo: { value: this.aoStrength },
        uLine: { value: this.lineStrength },
        uIdLine: { value: this.partLineStrength },
        uPx: { value: 1 },
      },
      depthTest: false,
      depthWrite: false,
      blending: THREE.NoBlending,
    });
    const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.mat);
    quad.frustumCulled = false;
    this.quadScene.add(quad);
  }

  /** Render `scene` through the post pass to the current (screen) target. */
  render(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera) {
    renderer.getDrawingBufferSize(this.size);
    const w = Math.max(1, this.size.x),
      h = Math.max(1, this.size.y);
    if (this.target.width !== w || this.target.height !== h) this.target.setSize(w, h);
    const u = this.mat.uniforms;
    u.uTexel.value.set(1 / w, 1 / h);
    u.uNearFar.value.set(camera.near, camera.far);
    u.uProjScale.value = h / (2 * Math.tan((camera.fov * Math.PI) / 360) * camera.zoom);
    u.uRadius.value = this.aoRadius;
    u.uAo.value = this.aoStrength;
    u.uLine.value = this.lineStrength;
    u.uIdLine.value = this.partLineStrength;
    u.uPx.value = Math.max(1, renderer.getPixelRatio());

    const prev = renderer.getRenderTarget();
    renderer.setRenderTarget(this.target);
    renderer.clear();
    renderer.render(scene, camera);
    renderer.setRenderTarget(prev);
    renderer.render(this.quadScene, this.quadCam);
    const prog = (renderer.properties.get(this.mat) as { currentProgram?: { diagnostics?: { runnable: boolean } } }).currentProgram;
    if (prog?.diagnostics && !prog.diagnostics.runnable) this.failed = true;
  }

  dispose() {
    this.target.depthTexture?.dispose();
    this.target.dispose();
    this.mat.dispose();
  }
}

const VERT = /* glsl */ `
precision highp float;
in vec3 position;
out vec2 vUv;
void main() {
  vUv = position.xy * 0.5 + 0.5;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const FRAG = /* glsl */ `
precision highp float;
precision highp sampler2D;
uniform sampler2D tColor;
uniform sampler2D tDepth;
uniform sampler2D tId;
uniform vec2 uTexel;
uniform vec2 uNearFar;
uniform float uProjScale;
uniform float uRadius;
uniform float uAo;
uniform float uLine;
uniform float uIdLine;
uniform float uPx;
in vec2 vUv;
out vec4 fragColor;

float linZ(float d) {
  float n = uNearFar.x, f = uNearFar.y;
  float z = d * 2.0 - 1.0;
  return 2.0 * n * f / (f + n - z * (f - n));
}
float depthAt(vec2 uv) { return linZ(texture(tDepth, uv).r); }

void main() {
  vec4 c = texture(tColor, vUv);
  float d0 = texture(tDepth, vUv).r;
  if (d0 >= 1.0) { fragColor = c; return; }   // background (or ghosts over background)
  float z = linZ(d0);

  // ---- contour lines: this pixel is in front of a neighbour by a clear depth step ----
  float line = 0.0;
  vec2 o = uTexel * uPx;
  float zs[4];
  zs[0] = depthAt(vUv + vec2(o.x, 0.0));
  zs[1] = depthAt(vUv - vec2(o.x, 0.0));
  zs[2] = depthAt(vUv + vec2(0.0, o.y));
  zs[3] = depthAt(vUv - vec2(0.0, o.y));
  float thr = 0.004 + z * 0.006;               // ~4-10 mm step at typical distances
  for (int i = 0; i < 4; i++) line = max(line, smoothstep(thr, thr * 3.0, zs[i] - z));
  // softer second ring widens lines slightly on hi-dpi screens
  float zr = min(min(depthAt(vUv + vec2(o.x, o.y) * 2.0), depthAt(vUv - vec2(o.x, o.y) * 2.0)),
                 min(depthAt(vUv + vec2(o.x, -o.y) * 2.0), depthAt(vUv + vec2(-o.x, o.y) * 2.0)));
  float zR = max(max(depthAt(vUv + vec2(o.x, o.y) * 2.0), depthAt(vUv - vec2(o.x, o.y) * 2.0)),
                 max(depthAt(vUv + vec2(o.x, -o.y) * 2.0), depthAt(vUv + vec2(-o.x, o.y) * 2.0)));
  line = max(line, 0.5 * smoothstep(thr, thr * 3.0, zR - z));

  // ---- part boundaries: neighbour belongs to another structure. Drawn on the farther side only
  // (or the higher id when level) so the line stays one pixel wide. MSAA-resolved ids at edges are
  // blends, which still differ from both sides, so they just read as part of the line.
  vec3 id0 = texture(tId, vUv).rgb;
  float edge = 0.0;
  // filled one by one: some Mali drivers refuse the vec2[4](...) array constructor
  // ("no default precision defined for variable 'vec2[4]'") and the whole pass fails
  vec2 offs[4];
  offs[0] = vec2(o.x, 0.0);
  offs[1] = vec2(-o.x, 0.0);
  offs[2] = vec2(0.0, o.y);
  offs[3] = vec2(0.0, -o.y);
  for (int i = 0; i < 4; i++) {
    vec3 idn = texture(tId, vUv + offs[i]).rgb;
    vec3 dd = abs(idn - id0);
    if (max(dd.r, max(dd.g, dd.b)) > 0.5 / 255.0 && dot(idn, vec3(1.0)) > 0.0) {
      float nearer = zs[i] < z - 1e-5 ? 1.0 : 0.0;
      edge = max(edge, nearer > 0.5 || (abs(zs[i] - z) <= 1e-5 && dot(idn - id0, vec3(1.0, 256.0, 65536.0)) > 0.0) ? 1.0 : 0.35);
    }
  }
  line = max(line, edge * uIdLine);

  // ---- depth AO: occluders closer than this pixel within a world-space radius ----
  float rpx = clamp(uRadius * uProjScale / z, 2.0 * uPx, 48.0 * uPx);
  float occ = 0.0;
  const int NS = 10;
  float ang = 0.0;
  for (int i = 0; i < NS; i++) {
    float t = (float(i) + 0.5) / float(NS);
    float a = ang + float(i) * 2.39996323;          // golden-angle spiral
    vec2 off = vec2(cos(a), sin(a)) * sqrt(t) * rpx * uTexel;
    float dz = z - depthAt(vUv + off);               // > 0: sample is in front (occluder)
    float rng = 1.0 - smoothstep(uRadius, uRadius * 3.0, dz);   // ignore far-away occluders
    occ += clamp(dz / uRadius, 0.0, 1.0) * rng;
  }
  occ /= float(NS);
  // skin: only a whisper of AO (faces would turn grey around the nose and eyes)
  float skin = 1.0 - smoothstep(0.6, 0.9, texture(tId, vUv).a);
  float ao = 1.0 - uAo * mix(1.0, 0.2, skin) * smoothstep(0.0, 0.6, occ);

  // ink: darken toward a deep warm brown rather than black
  vec3 ink = c.rgb * vec3(0.30, 0.22, 0.20);
  vec3 rgb = c.rgb * ao;
  rgb = mix(rgb, ink, line * uLine * mix(1.0, 0.5, skin));
  fragColor = vec4(rgb, c.a);
}
`;

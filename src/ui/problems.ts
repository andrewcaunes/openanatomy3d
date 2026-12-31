/** A visible report of what went wrong (a phone that cannot draw the model would otherwise show an
 * empty screen): uncaught errors, shaders the graphics chip refuses, lost or full graphics memory. */
import type * as THREE from 'three';
import { h } from './dom';
import { t } from '../i18n';

const problems: string[] = [];
let box: HTMLElement | null = null;
let gpu = '';
let gl: WebGLRenderingContext | WebGL2RenderingContext | null = null;

export function reportProblem(msg: string) {
  msg = msg.replace(/\s+/g, ' ').trim().slice(0, 600);
  if (!msg || problems.includes(msg) || problems.length >= 6) return;
  problems.push(msg);
  console.error(msg);
  box?.remove();
  box = h(
    'div.problems',
    { role: 'alert' },
    h('div.ph', {}, h('b', {}, t('Something went wrong')), h('button', { 'aria-label': t('Close'), onclick: () => box?.remove() }, '×')),
    h('ul', {}, ...problems.map((p) => h('li', {}, p))),
    gpu ? h('div.gpu', {}, gpu) : '',
  );
  document.body.append(box);
}

/** listen for errors from the start (before the 3D view exists) */
export function watchErrors() {
  window.addEventListener('error', (e) => {
    if (/ResizeObserver loop/.test(e.message)) return;   // harmless, browsers report it as an error
    reportProblem(`${e.message}${e.filename ? ` (${e.filename.split('/').pop()}:${e.lineno})` : ''}`);
  });
  window.addEventListener('unhandledrejection', (e) => reportProblem(String((e.reason as Error)?.message ?? e.reason)));
}

/** the 3D view: its graphics chip, shader failures and lost context */
export function watchRenderer(renderer: THREE.WebGLRenderer) {
  gl = renderer.getContext();
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const name = info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  const v2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
  gpu = `${name} · WebGL ${v2 ? 2 : 1} · max texture ${gl.getParameter(gl.MAX_TEXTURE_SIZE)} · vertex uniforms ${gl.getParameter(gl.MAX_VERTEX_UNIFORM_VECTORS)} · ${navigator.userAgent}`;
  renderer.debug.onShaderError = (g, program, vs, fs) => {
    const log = [g.getProgramInfoLog(program), g.getShaderInfoLog(vs), g.getShaderInfoLog(fs)].filter(Boolean).join(' ');
    // the outline/shading pass is optional: the viewer draws without it (PostFX.failed)
    if (g.getShaderSource(fs)?.includes('uniform sampler2D tId')) return console.warn(`Outlines off on this device: ${log}`);
    reportProblem(`The graphics chip could not compile a shader: ${log || 'no details given'}`);
  };
  renderer.domElement.addEventListener('webglcontextlost', () =>
    reportProblem(t('The browser stopped the 3D view (WebGL context lost): usually the graphics memory is full. Reload, and hide systems you do not need.')),
  );
}

/** an error the graphics chip recorded silently (a buffer too big for its memory...) */
export function checkGraphics() {
  if (!gl) return;
  const e = gl.getError();
  // other errors follow from a failure already reported (or from the optional outline pass)
  if (e === gl.OUT_OF_MEMORY) reportProblem(t('The graphics memory is full (WebGL OUT_OF_MEMORY): part of the model could not be drawn.'));
}

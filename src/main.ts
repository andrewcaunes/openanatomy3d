import './style.css';
import { App } from './app';
import { watchErrors } from './ui/problems';

watchErrors();

const app = new App(document.getElementById('app')!);
if (import.meta.env.DEV) (window as unknown as { app: App }).app = app; // console debugging

// installable, offline-capable web app (production builds only: the dev server must not be cached)
if (import.meta.env.PROD && 'serviceWorker' in navigator)
  window.addEventListener('load', () => navigator.serviceWorker.register(`${import.meta.env.BASE_URL}sw.js`).catch(() => {}));

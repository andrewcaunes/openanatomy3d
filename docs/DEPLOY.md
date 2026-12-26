# Deploying the app (a short primer)

## What "building" means here

`npm run build` runs two things:
1. `tsc --noEmit`: type-checks the TypeScript (catches bugs; outputs nothing).
2. `vite build`: bundles and minifies `src/` into a few JS/CSS files with hashed names, and copies
   `public/` (the models) next to them. The result is the `dist/` folder.

`dist/` is a **static website**: there's no server code, so any static host works. Try it locally:

```bash
npm run build && npm run preview   # serves dist/ at http://localhost:4173
```

## Option A: GitHub Pages (free, already set up)

The workflow in `.github/workflows/deploy.yml` builds the site on every push to `main` and
publishes it. To turn it on, once:

1. Push the repo to GitHub.
2. On GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. Push again (or re-run the workflow). The site appears at
   `https://<user>.github.io/<repo>/`, here `https://andrewcaunes.github.io/open-anatomy-3d/`.

Because the site lives under `/<repo>/`, the workflow sets `BASE_PATH=/<repo>/` so Vite prefixes
all URLs correctly.

Limits: GitHub Pages sites should stay under 1 GB and 100 GB/month of traffic. This app is ~60 MB.

## Option B: Cloudflare Pages / Netlify / Vercel

All three take "build command `npm run build`, output folder `dist`". Cloudflare Pages has no
bandwidth limit on the free plan and serves files with Brotli. Connect the GitHub repo in their
dashboard; no config file is needed.

## Caching and compression notes

- Model files are already gzip-compressed (`.bin.gz`) and decompressed in a web worker, so hosts
  that don't compress binary files still serve them small.
- Vite gives JS/CSS hashed filenames, so they can be cached forever. If you change models and
  want instant updates for returning visitors, bump a `?v=` query in `AnatomyModel.ts` or add a
  hash to the model filenames.

## Custom domain

Buy a domain, then add it in the host's settings (GitHub Pages: Settings → Pages → Custom domain)
and create the DNS record they show you. HTTPS is automatic on all the hosts above.

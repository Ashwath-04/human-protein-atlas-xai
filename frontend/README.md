# Frontend: Next.js + TypeScript + Tailwind

The web demo for the HPA protein-localization model. All pages are statically
prerendered. Prediction and Grad-CAM requests go from the browser straight to the
FastAPI backend (`NEXT_PUBLIC_API_URL`). No model runs on Vercel.

| Route | Content |
|---|---|
| `/` | Project, dataset, model, headline metric, disclaimer |
| `/predict` | Upload 4 channel PNGs (or an RGB image for **demo mode**), see thresholded predictions and top-k bars |
| `/explain` | Original, 4 channels, Grad-CAM, overlay with opacity slider; pick any of the 28 classes |
| `/model` | Architecture, input channels, training config, per-class thresholds |
| `/performance` | Macro/micro F1, threshold-strategy comparison, per-class F1 and outcome table, training curves, label distribution |

The uploaded image set lives in a React context (`components/InputProvider.tsx`), so it
carries over from Predict to Explain.

## Data

- `lib/data/results.json` is written by `python scripts/sync_frontend.py` from the
  exported evaluation. Its `status` is `pending` until a model is trained, and the
  Performance page then shows a notice instead of numbers.
- `public/samples/` is written by `python scripts/export_samples.py`: a few held-out
  **test** images to try with one click.

## Local development

```bash
cp .env.example .env.local      # NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev                     # http://localhost:3000
```

Start the backend in another terminal (see the root README).

## Deploy to Vercel

1. Push the repository to GitHub.
2. In Vercel: **Add New → Project**, import the repo, set **Root Directory = `frontend`**
   (framework preset Next.js is auto-detected).
3. Add the environment variable `NEXT_PUBLIC_API_URL` = your backend URL, e.g.
   `https://<user>-hpa-api.hf.space` (no trailing slash), for Production and Preview.
4. Deploy. Then set `ALLOWED_ORIGINS=https://<your-app>.vercel.app` on the backend
   (`*.vercel.app` preview URLs are already allowed by `ALLOWED_ORIGIN_REGEX`).

CLI alternative: `npm i -g vercel && cd frontend && vercel --prod`, then add the
env var with `vercel env add NEXT_PUBLIC_API_URL`.

`NEXT_PUBLIC_*` variables are inlined at build time, so redeploy after changing it.

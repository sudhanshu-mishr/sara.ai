# SARA Hinglish Studio

A static Vite/React/TypeScript testing workspace for audio and Roman Hinglish text.
There is no inference server, paid AI API, or synthesized voice. Vercel Web Analytics records page traffic only; audio and transcripts are not analytics events.
Text and decoded audio stay in browser workers. Models are loaded only after the
user clicks a run/load button. Merely visiting, choosing an example, opening model
details, selecting a file, or recording does not load models.

## Models and actual behavior

**Speech:** multilingual `onnx-community/whisper-base`, revision
`27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c`, using Transformers.js 3.8.1 and
CPU/WASM q8. This is a pretrained speech model, explicitly labeled in the UI.
The unsuccessful custom speech-training experiment is not deployed here.
The selected encoder/merged decoder weigh 76,894,629 bytes; tokenizer/config
assets bring the initial model download to approximately 80 MB, excluding runtime.
Audio is transcribed, not translated. Language defaults to Hindi for the intended
Hindi-heavy Hinglish use case; English remains available for English recordings.
The old automatic-detection option was removed: Transformers.js 3.8.1 falls back
to English when the language is omitted instead of detecting it.
This is a decoding preference, not an additional speech-training claim.
Decode settings are deterministic greedy
generation, 30-second chunks, 5-second overlap, and at most 440 new tokens per
chunk. Speech recognition can make mistakes; the original output is retained.

**Roman text:** the actual 100-update v1 IndicXlit model, exported to int8 ONNX,
behind 237 reviewed word preferences and six phrase rules. It is not a canned
example lookup. The deployed checkpoint SHA256 is
`846ce1a48bc600c55cc351c686216e0d0f5a97916ae091912dcadb9e220761e0`.
The v2 adaptation was evaluated separately and not selected for deployment.
Encoder, decoder, and vocabulary total 14,796,544 bytes. See the engine's
`src/romanizer` API and the accompanying export manifest for exact provenance.
Existing Latin text, protected URLs/email, numbers, punctuation, and separators
pass through the formatting layer. Script conversion does not repair ASR errors.

Both workers use `onnxruntime-web` version
`1.22.0-dev.20250409-89f8206ba4`, with one WASM thread. Cross-origin isolation and
a GPU are not required. Workers are terminated on cancellation so active WASM
execution stops; the next run reloads the worker. Browser caches may retain
downloaded model files. The UI never substitutes a fake transcript on failure.

## Local setup

Use Node 22.12 or newer. From this directory:

```bash
ONNXRUNTIME_NODE_INSTALL_CUDA=skip npm ci
npm run dev
```

The environment variable prevents Transformers.js's optional Node dependency
from downloading an unused CUDA package. `web/.npmrc` sets the corresponding npm
configuration as well. No CUDA/GPU backend is used by the site.

The dev server binds to `127.0.0.1:5173`. For access from another host, explicitly
override the Vite `--host` option when your environment permits it.

## Required Roman model assets

Before inference or production build, place the approved exported browser bundle
at `public/models/romanizer/`. It must contain:

```text
manifest.json
vocabulary.json
encoder.int8.onnx
decoder.int8.onnx
LICENSE.IndicXlit.txt
```

These are the browser ONNX exports, not the PyTorch `.pt` file from the earlier
CPU bundle. `scripts/check-model-assets.mjs` validates the selected checkpoint,
file sizes, file hashes, and license before production build. There is no silent
production fallback when these assets are missing or invalid.

The `predev` and `prebuild` scripts copy the four matching WASM/MJS runtime assets
from the installed package into `public/onnx/`. Those generated runtime copies
are excluded from Git. Fonts are packaged locally, with no external font request.

## Build and deployment

```bash
npm test
npm run build
npm run preview
```

Deploy `web/dist` as static files. Set the Vercel project root to `web`; `web/vercel.json` supplies the static
build and compatible browser headers. The selected model assets are versioned
in this repository, so a fresh checkout is sufficient for a reproducible build. The model files and `/onnx/` runtime files must be included in that
build. No API route or secret is needed. If installing from the repository root,
keep `ONNXRUNTIME_NODE_INSTALL_CUDA=skip` in the build environment.

The speech model is fetched directly from the pinned Hugging Face revision after
a user action. Content policy, if configured, must permit model GET requests to
Hugging Face and its model CDN redirects, workers from the site, local font files,
WASM compilation, and `blob:` audio previews. Audio is never sent in those model
requests. HTTPS is needed for microphone access outside localhost.

## Limits and review

- Audio: up to 60 seconds and 25 MB. Overlong clips are rejected without truncation.
- Recording: starts only after an explicit click and browser permission; tracks
  are stopped when recording ends or the component leaves the page.
- Text: up to 2,000 input characters. Original text is preserved beside the result.
- Browser decoding support varies. WAV and MP3 are useful alternatives when a
  browser cannot decode an uploaded format.
- If speech completes but Roman conversion fails or is canceled, the original
  transcript remains available for editing and download.
- A repetition heuristic adds a review note without altering a recognized
  transcript. Hindi-mode output containing Latin text but no Devanagari also
  receives a review note because the recognizer may have changed languages.
  These notes are not calibrated confidence or accuracy scores.

## Checks

`npm test` runs thirteen focused checks covering file types and size, known-duration
rejection before full PCM allocation, cancellation and media cleanup, a bounded
metadata timeout, silent/nonfinite samples, constant DC and effectively silent
audio rejection, quiet audio acceptance without changing samples, and
non-rewriting repetition and script-review flags. Indefinite recorder metadata falls back to the
authoritative decoded-duration check. `npm run build` checks TypeScript and actual model-asset integrity.

The optional real-browser smoke uses Playwright and a real local Roman model:

```bash
npx playwright install chromium --only-shell
SARA_STUDIO_URL=http://127.0.0.1:5173 node scripts/browser-check.mjs
```

Set `SARA_CHROMIUM_PATH` to an existing Chromium binary if needed, and
`SARA_BROWSER_CHECK_DIR` to choose an output directory. The check covers initial
network/microphone inactivity, microphone track cleanup, keyboard tabs, example
selection, mobile overflow, cancellation, recovery, and a real trained-model
export probe. A simulated browser microphone is used only to check recording
lifecycle; no simulated audio is represented as a real model-quality result.
The script creates a receipt only after its assertions pass. Browser installation
or runtime limitations must be reported rather than described as a passing test.

## Primary references

- [Transformers.js 3.8.1 React worker/lazy-loading guide](https://huggingface.co/docs/transformers.js/v3.8.1/en/tutorials/react)
- [Transformers.js 3.8.1 ASR pipeline API](https://huggingface.co/docs/transformers.js/v3.8.1/en/api/pipelines)
- [Pinned Whisper Base ONNX model](https://huggingface.co/onnx-community/whisper-base/tree/27a07b4b52b3a4c5886134bb4320e93e1a4bbc7c)
- [Upstream Whisper model](https://huggingface.co/openai/whisper-base)
- [AI4Bharat IndicXlit](https://github.com/AI4Bharat/IndicXlit)

See [MODEL_CARD.md](MODEL_CARD.md) for model lineage, the additional training run,
its failed promotion gate, and the difference between speech and Roman output.

## Interaction lab and traffic analytics

The supplied StickerFlood component is stored at `src/components/ui/sticker-flood.tsx`, adapted to the existing Vite/React/TypeScript app and scoped CSS. No shadcn or Tailwind migration is needed for its functionality: the six utility-style layout classes are represented in `src/components/fluid-lab.css`. The app already has TypeScript. If adding shadcn/Tailwind for future components, follow https://ui.shadcn.com/docs/installation/vite in the web directory rather than replacing the existing studio CSS. The particle effect uses WebGL2, inline SVG art, visibility-based activation and a static fallback; no external images or new animation libraries are required. It stops while recording, running models, or pausing motion. It is illustrative, not a model trace.

Enable **Web Analytics** for the existing sara-hinglish-studio project in Vercel's Analytics tab, deploy the app, then visit it and check the network for the page-view request and the dashboard for traffic. The React entry point uses `@vercel/analytics/react` (not the Next.js wrapper). Only standard page-view telemetry is enabled; no audio, transcripts, inputs, or custom events are passed. Query strings and fragments are removed from page URLs before sending. The existing same-origin content policy allows the production analytics script and endpoint. Ad blockers may prevent tracking. Analytics is distinct from the local AI inference and is subject to the Vercel plan's limits.

## Editorial landing experience

The full site uses a light, landscape-led design adapted from the supplied Floo scroll reference. The typed React component is in `src/components/ui/floo-landing-scroll.tsx`, and the matching site styles are in `src/editorial.css`. It uses page scrolling rather than a nested scroll trap, scroll-driven hero collapse and chapter reveals, a labeled illustrative demo, real studio anchors, and a stacked accessible layout on narrow/short screens and in reduced-motion mode. The existing Vite, TypeScript and scoped CSS structure is preserved (no Tailwind or shadcn migration). For future shadcn components, use the official Vite setup at https://ui.shadcn.com/docs/installation/vite.

The four decorative landscape assets use the supplied reference CDN URLs; locally rendered SVG landscapes serve as a fallback. The content security policy permits images only from that additional host, not scripts, audio or model requests. Audio, text, model loading, recognition, Romanization, worker cancellation, and training logic are unchanged. Vercel page-view analytics remain configured. No example animation is represented as a real model output.

# Browser demo

The model running entirely in a web page: no server, no GPU, nothing uploaded.

| File | What it is |
|---|---|
| `index.html`, `app.js` | The page. `app.js` is the JavaScript twin of `voicemodel/infer.py`. |
| `models/*.onnx`, `models/meta.json` | The networks, exported by `python -m voicemodel.export_onnx`. |
| `voices/` | Four sample reference voices with their transcripts. |
| `check.mjs` | Headless-browser driver used by `scripts/check_web.py`. |

## How it works

- **Text**: the page loads this project's own Python text code (`src/voicemodel/text/`)
  under [Pyodide](https://pyodide.org), so normalisation, language tagging and
  tokenising are the same code as in training, not a JavaScript rewrite.
- **Networks**: five ONNX graphs run with [onnxruntime-web](https://onnxruntime.ai)
  (WebAssembly). The Fourier transforms are built into the graphs as convolutions.
- **Sampling loop**: durations, alignment of the reference, Euler steps and
  guidance are plain JavaScript in `app.js`.

## Run it locally

```bash
python -m http.server 8000        # from the repository root
# open http://localhost:8000/web/
```

Opened from `localhost` the page reads the models from this folder. Anywhere
else it reads them from this repository on GitHub, so the two page files can be
hosted on any static host (a Hugging Face static Space, Vercel, GitHub Pages).

## Rebuild after training

```bash
pip install -e ".[web]"
python -m voicemodel.export_onnx --ckpt checkpoints/cpu_small.pt --out web/models
python scripts/check_web.py --ckpt checkpoints/cpu_small.pt   # needs Node with Playwright
```

The check feeds the browser the same starting noise as PyTorch and compares the
two waveforms; they agree to within 0.002 on a scale of -1 to 1.

## Sample voices

`seen_*` clips are held-out recordings of speakers in the training set
(IndicTTS Hindi, IIT Madras). `unseen_hi_male` is from SYSPIN (IISc) and
`unseen_en_speaker` from IndicTTS English; neither speaker was trained on.
IndicTTS is under the IIT Madras licence (redistribution allowed), SYSPIN under CC BY 4.0.

## Hosting

`space/` holds the two files of the Hugging Face static Space
(`sauravssss/voice-model-demo`): a card and a 45-line page that loads
`index.html` and `app.js` from this repository. The Space therefore follows
whatever is on the default branch here, a few minutes after each push. The
`custom_headers` in its card switch on cross-origin isolation, which lets the
networks use several CPU threads.

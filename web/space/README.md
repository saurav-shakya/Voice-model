---
title: Voice-model demo
emoji: 🗣️
colorFrom: red
colorTo: yellow
sdk: static
pinned: false
short_description: Hindi, Hinglish and Indian English voice cloning
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Voice-model demo

Type Hindi, Hinglish or Indian English, pick a voice, and the model speaks the
text in that voice. The model runs entirely in the browser (ONNX on
WebAssembly); nothing typed or uploaded leaves the device.

- Code, training recipe and benchmark: https://github.com/saurav-shakya/Voice-model
- The page (`index.html`, `app.js`) is a copy of `web/` in that repository. It
  downloads the networks, the sample voices and the text front end from the
  repository, so retraining and pushing there updates this demo.
- The current checkpoint is a small research model (8.6 million parameters,
  trained on a CPU). It proves the system end to end; it is not a finished voice.

Only clone a voice you have permission to use.

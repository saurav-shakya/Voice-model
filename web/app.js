// Voice-model in the browser: the same pipeline as voicemodel/infer.py, with the
// networks run by onnxruntime-web and the text front end run by the project's
// own Python code under Pyodide. Nothing is sent to a server.

const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const PYODIDE_DIST = "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/";
const REPO_RAW = "https://raw.githubusercontent.com/saurav-shakya/Voice-model/HEAD/";

const query = new URLSearchParams(location.search);
const isLocal = ["localhost", "127.0.0.1"].includes(location.hostname);
const BASE = query.get("base") || (isLocal ? "../" : REPO_RAW);
const MODELS = BASE + "web/models/";
const VOICES = BASE + "web/voices/";
const BENCH = BASE + "web/bench/";
const TEXT_SOURCE = BASE + "src/voicemodel/text/";
const TEXT_FILES = ["__init__.py", "normalize.py", "numbers.py", "romanize.py", "script.py",
                    "tokenizer.py", "chunk.py", "lexicon.json"];

const SAMPLE_RATE = 24000;
const N_MELS = 100;
const MAX_REF_SECONDS = 12;
const TARGET_PEAK = 0.9;

const $ = (id) => document.getElementById(id);
const state = { meta: null, sessions: {}, frontend: null, voices: [], reference: null };

// ------------------------------------------------------------------ loading

function setStatus(text, fraction) {
  $("status").textContent = text;
  const bar = $("progress");
  bar.hidden = fraction === undefined;
  if (fraction !== undefined) bar.value = fraction;
}

async function fetchBytes(url, label) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not download ${url} (${response.status})`);
  const total = Number(response.headers.get("content-length")) || 0;
  const reader = response.body.getReader();
  const parts = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    received += value.length;
    if (label) setStatus(`${label} (${(received / 1e6).toFixed(1)} MB)`, total ? received / total : undefined);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const part of parts) { bytes.set(part, offset); offset += part.length; }
  return bytes;
}

async function loadSession(name) {
  if (!state.sessions[name]) {
    const bytes = await fetchBytes(`${MODELS}${name}.onnx`, `Downloading ${name} network`);
    state.sessions[name] = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  }
  return state.sessions[name];
}

async function loadFrontend() {
  if (state.frontend) return state.frontend;
  setStatus("Loading the text front end");
  const py = await loadPyodide({ indexURL: PYODIDE_DIST });
  py.FS.mkdirTree("/pkg/voicemodel/text");
  py.FS.writeFile("/pkg/voicemodel/__init__.py", "");
  await Promise.all(TEXT_FILES.map(async (name) => {
    py.FS.writeFile(`/pkg/voicemodel/text/${name}`, await fetchBytes(TEXT_SOURCE + name));
  }));
  py.runPython(`
import json, sys
sys.path.insert(0, "/pkg")
from voicemodel.text import encode, normalize
from voicemodel.text.chunk import split_sentences

def frontend(text, split):
    text = normalize(text)
    out = []
    for chunk in (split_sentences(text) if split else [text]):
        ids, tags = encode(chunk, normalized=True)
        if ids:
            out.append({"text": chunk, "ids": ids, "tags": tags})
    return json.dumps(out)
`);
  const fn = py.globals.get("frontend");
  state.frontend = (text, split) => JSON.parse(fn(text, split));
  return state.frontend;
}

async function loadEverything() {
  ort.env.wasm.wasmPaths = ORT_DIST;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  state.meta = await (await fetch(MODELS + "meta.json")).json();
  await loadFrontend();
  for (const name of ["text", "decoder", "vocoder", "style", "mel"]) await loadSession(name);
}

// -------------------------------------------------------------------- audio

async function decodeAudio(arrayBuffer) {
  // Decoding in a 24 kHz context resamples to the model's sample rate.
  const Context = self.OfflineAudioContext || self.webkitOfflineAudioContext;
  const context = new Context(1, 1, SAMPLE_RATE);
  const buffer = await context.decodeAudioData(arrayBuffer);
  const mono = new Float32Array(buffer.length);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const channel = buffer.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / buffer.numberOfChannels;
  }
  return mono;
}

function trimSilence(wav, topDb = 40, margin = 0.1) {
  const frame = 512;
  if (wav.length < frame * 2) return wav;
  const count = Math.floor(wav.length / frame);
  const energy = new Float64Array(count);
  let loudest = 0;
  for (let f = 0; f < count; f++) {
    let sum = 0;
    for (let i = f * frame; i < (f + 1) * frame; i++) sum += wav[i] * wav[i];
    energy[f] = sum / frame;
    loudest = Math.max(loudest, energy[f]);
  }
  loudest = Math.max(loudest, 1e-10);
  let first = -1, last = -1;
  for (let f = 0; f < count; f++) {
    if (10 * Math.log10(energy[f] / loudest + 1e-10) > -topDb) { if (first < 0) first = f; last = f; }
  }
  if (first < 0) return wav;
  const pad = Math.floor(margin * SAMPLE_RATE);
  return wav.subarray(Math.max(0, first * frame - pad), Math.min(wav.length, (last + 1) * frame + pad));
}

function peak(wav) {
  let p = 0;
  for (let i = 0; i < wav.length; i++) p = Math.max(p, Math.abs(wav[i]));
  return p;
}

/** Clean a reference waveform the way training audio was cleaned; returns its mel [frames * 100]. */
async function referenceMel(wav) {
  let mean = 0;
  for (let i = 0; i < wav.length; i++) mean += wav[i];
  mean /= wav.length || 1;
  let clean = Float32Array.from(wav, (v) => v - mean);
  clean = trimSilence(clean).slice(0, MAX_REF_SECONDS * SAMPLE_RATE);
  const gain = TARGET_PEAK / Math.max(peak(clean), 1e-5);
  for (let i = 0; i < clean.length; i++) clean[i] *= gain;
  const session = await loadSession("mel");
  const { mel } = await session.run({ wav: new ort.Tensor("float32", clean, [1, clean.length]) });
  return { data: mel.data, frames: mel.dims[1] };
}

function encodeWav(samples) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (offset, s) => { for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i)); };
  text(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); text(8, "WAVE"); text(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true); view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true); text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    view.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), true);
  }
  return new Blob([view], { type: "audio/wav" });
}

// ---------------------------------------------------------------- synthesis

/** Monotonic alignment search: frames per token under a unit-variance Gaussian. */
function alignTokens(mu, tokens, mel, frames) {
  const NEG = -1e30;
  const logp = new Float32Array(tokens * frames);
  for (let l = 0; l < tokens; l++) {
    let norm = 0;
    for (let d = 0; d < N_MELS; d++) norm += mu[l * N_MELS + d] ** 2;
    for (let t = 0; t < frames; t++) {
      let dot = 0;
      for (let d = 0; d < N_MELS; d++) dot += mu[l * N_MELS + d] * mel[t * N_MELS + d];
      logp[l * frames + t] = dot - 0.5 * norm;   // the |mel|^2 term is the same for every token
    }
  }
  const q = new Float32Array(tokens * frames).fill(NEG);
  q[0] = logp[0];
  for (let t = 1; t < frames; t++) {
    const lo = Math.max(0, tokens - (frames - t)), hi = Math.min(tokens - 1, t);
    for (let l = lo; l <= hi; l++) {
      const stay = q[l * frames + t - 1];
      const move = l > 0 ? q[(l - 1) * frames + t - 1] : NEG;
      q[l * frames + t] = logp[l * frames + t] + Math.max(stay, move);
    }
  }
  const durations = new Int32Array(tokens);
  let l = tokens - 1;
  for (let t = frames - 1; t >= 0; t--) {
    durations[l] += 1;
    if (l > 0 && (l === t || q[(l - 1) * frames + t - 1] > q[l * frames + t - 1])) l -= 1;
  }
  return durations;
}

function gaussianNoise(length) {
  const out = new Float32Array(length);
  for (let i = 0; i < length; i += 2) {
    const radius = Math.sqrt(-2 * Math.log(1 - Math.random())), angle = 2 * Math.PI * Math.random();
    out[i] = radius * Math.cos(angle);
    if (i + 1 < length) out[i + 1] = radius * Math.sin(angle);
  }
  return out;
}

const int64 = (values, dims) => new ort.Tensor("int64", BigInt64Array.from(values, (v) => BigInt(v)), dims);

/**
 * Generate normalised log-mel for one chunk of text; the JavaScript twin of
 * VoiceModel.synthesize. `ref` is {mel, frames, ids, tags} or null; `ref.ids`
 * (the reference transcript) switches on in-context cloning.
 */
async function synthesizeChunk(chunk, ref, options, onStep) {
  const { steps, guidance, speed } = options;
  const meta = state.meta, styleDim = meta.config.style_dim, textDim = meta.config.text_dim;
  const nullStyle = Float32Array.from(meta.null_style);
  const inContext = Boolean(ref && ref.ids);
  let nRef = ref ? ref.frames : 0;

  let style = nullStyle;
  if (ref) {
    const out = await (await loadSession("style")).run({ mel: new ort.Tensor("float32", ref.mel, [1, nRef, N_MELS]) });
    style = out.style.data;
  }
  // The model first "speaks" a comma and a space, and those frames are cut off
  // below; without this lead-in the first word comes out clipped.
  const lead = meta.lead_in_ids || [];
  const textIds = [...lead, ...chunk.ids], textTags = [...lead.map(() => 0), ...chunk.tags];
  const ids = inContext ? [...ref.ids, meta.space_id, ...textIds] : textIds;
  const tags = inContext ? [...ref.tags, 0, ...textTags] : textTags;
  const nRefTokens = inContext ? ref.ids.length + 1 : 0;
  const tokens = ids.length;
  const text = await (await loadSession("text")).run({
    ids: int64(ids, [1, tokens]), tags: int64(tags, [1, tokens]),
    style: new ort.Tensor("float32", style, [1, styleDim]),
  });
  const h = text.h.data, mu = text.mu.data;
  const predicted = Float32Array.from(text.log_dur.data, (v) => Math.exp(v) / speed);

  const durations = new Int32Array(tokens);
  if (inContext) {
    // The reference durations are known exactly: align its text to its audio,
    // and use the predictor's error on that part to match the speaker's pace.
    const refDurations = alignTokens(mu, nRefTokens, ref.mel, nRef);
    let predictedRef = 0;
    for (let i = 0; i < nRefTokens; i++) predictedRef += predicted[i];
    const pace = Math.min(1.8, Math.max(0.6, nRef / (predictedRef * speed)));
    for (let i = 0; i < tokens; i++) {
      durations[i] = i < nRefTokens ? refDurations[i] : Math.max(1, Math.round(predicted[i] * pace));
    }
  } else {
    nRef = 0;
    for (let i = 0; i < tokens; i++) durations[i] = Math.max(1, Math.round(predicted[i]));
  }
  const total = durations.reduce((a, b) => a + b, 0);

  // Batch of two for guidance: [conditioned, unconditioned].
  const textFrames = new Float32Array(2 * total * textDim);
  for (let i = 0, frame = 0; i < tokens; i++) {
    const row = h.subarray(i * textDim, (i + 1) * textDim);
    for (let k = 0; k < durations[i]; k++, frame++) textFrames.set(row, frame * textDim);
  }
  const prompt = new Float32Array(2 * total * N_MELS);
  if (nRef) prompt.set(ref.mel.subarray(0, nRef * N_MELS));
  const styles = new Float32Array(2 * styleDim);
  styles.set(style); styles.set(nullStyle, styleDim);

  const size = total * N_MELS;
  const x = options.noise ? Float32Array.from(options.noise.subarray(0, size)) : gaussianNoise(size);
  const decoder = await loadSession("decoder");
  const batch = guidance > 0 ? 2 : 1;
  const feeds = {
    prompt: new ort.Tensor("float32", prompt.subarray(0, batch * size), [batch, total, N_MELS]),
    text: new ort.Tensor("float32", textFrames.subarray(0, batch * total * textDim), [batch, total, textDim]),
    style: new ort.Tensor("float32", styles.subarray(0, batch * styleDim), [batch, styleDim]),
  };
  const both = new Float32Array(batch * size);
  for (let step = 0; step < steps; step++) {
    const t = Math.fround(step / steps), dt = 1 / steps;
    both.set(x);
    if (batch === 2) both.set(x, size);
    const { velocity } = await decoder.run({
      ...feeds, x: new ort.Tensor("float32", both, [batch, total, N_MELS]),
      t: new ort.Tensor("float32", new Float32Array(batch).fill(t), [batch]),
    });
    const v = velocity.data;
    for (let i = 0; i < size; i++) {
      const guided = batch === 2 ? v[i] + guidance * (v[i] - v[size + i]) : v[i];
      x[i] += dt * guided;
    }
    if (onStep) await onStep(step + 1, steps);
  }
  let start = nRef;
  if (lead.length) {
    let leadEnd = 0;
    for (let i = 0; i < nRefTokens + lead.length; i++) leadEnd += durations[i];
    start = Math.max(nRef, leadEnd - meta.lead_in_keep_frames);
  }
  return { mel: x.subarray(start * N_MELS), frames: total - start };
}

/** Text + optional reference -> Float32Array waveform at 24 kHz. */
async function clone(text, reference, options, onProgress) {
  const frontend = await loadFrontend();
  const chunks = frontend(text, true);
  let ref = null;
  if (reference) {
    const mel = await referenceMel(reference.wav);
    ref = { mel: mel.data, frames: mel.frames, ids: null, tags: null };
    const transcript = reference.text ? frontend(reference.text, false) : [];
    if (transcript.length && transcript[0].ids.length + 1 <= mel.frames) {
      ref.ids = transcript[0].ids; ref.tags = transcript[0].tags;
    }
  }
  const vocoder = await loadSession("vocoder");
  const pause = new Float32Array(Math.floor(0.15 * SAMPLE_RATE));
  const pieces = [];
  for (let c = 0; c < chunks.length; c++) {
    const out = await synthesizeChunk(chunks[c], ref, options, async (step, steps) => {
      if (onProgress) await onProgress((c + step / steps) / chunks.length, c + 1, chunks.length);
    });
    const { wav } = await vocoder.run({ mel: new ort.Tensor("float32", out.mel, [1, out.frames, N_MELS]) });
    pieces.push(Float32Array.from(wav.data), pause);
  }
  pieces.pop();
  const result = new Float32Array(pieces.reduce((n, p) => n + p.length, 0));
  let offset = 0;
  for (const piece of pieces) { result.set(piece, offset); offset += piece.length; }
  const gain = Math.min(1, TARGET_PEAK / Math.max(peak(result), 1e-5));
  for (let i = 0; i < result.length; i++) result[i] *= gain;
  return result;
}

// ----------------------------------------------------------------------- UI

async function chooseVoice() {
  const choice = $("voice").value;
  $("upload-row").hidden = choice !== "upload";
  $("ref-text-row").hidden = choice === "none";
  $("ref-player").hidden = true;
  state.reference = null;
  if (choice === "none") return;
  if (choice === "upload") {
    const file = $("upload").files[0];
    if (!file) return;
    state.reference = { wav: await decodeAudio(await file.arrayBuffer()) };
    $("ref-player").src = URL.createObjectURL(file);
  } else {
    const voice = state.voices.find((v) => v.id === choice);
    const bytes = await fetchBytes(VOICES + voice.file);
    state.reference = { wav: await decodeAudio(bytes.buffer.slice(0)) };
    $("ref-text").value = voice.text;
    $("ref-player").src = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
  }
  $("ref-player").hidden = false;
}

async function generate() {
  const text = $("text").value.trim();
  if (!text) { setStatus("Type something to say first."); return; }
  $("generate").disabled = true;
  try {
    const options = {
      steps: Number($("steps").value), guidance: Number($("guidance").value), speed: Number($("speed").value),
    };
    const reference = state.reference ? { wav: state.reference.wav, text: $("ref-text").value.trim() } : null;
    const started = performance.now();
    setStatus("Generating", 0);
    const wav = await clone(text, reference, options, async (fraction, chunk, chunks) => {
      setStatus(`Generating sentence ${chunk} of ${chunks}`, fraction);
      await new Promise((resolve) => setTimeout(resolve));   // let the page repaint
    });
    const seconds = (performance.now() - started) / 1000, audio = wav.length / SAMPLE_RATE;
    const url = URL.createObjectURL(encodeWav(wav));
    $("player").src = url; $("download").href = url; $("result").hidden = false;
    setStatus(`Made ${audio.toFixed(1)} s of audio in ${seconds.toFixed(1)} s on this device.`);
  } catch (error) {
    console.error(error);
    setStatus(`Something went wrong: ${error.message}`);
  } finally {
    $("generate").disabled = false;
  }
}

// ---------------------------------------------------------------- benchmark

const BUCKETS = {
  hi: "Hindi", hinglish_roman: "Hinglish, Roman script", hinglish_mixed: "Hinglish, mixed script", en_in: "Indian English",
};

function element(tag, properties = {}, children = []) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

const percent = (value) => (value == null ? "n/a" : `${(100 * value).toFixed(0)}%`);
const score = (value) => (value == null ? "n/a" : value.toFixed(2));
// rtf = seconds of computing per second of audio, measured on 4 CPU cores
const speed = (rtf) => (rtf == null ? "" : rtf <= 1 ? `${(1 / rtf).toFixed(1)}x faster than real time on a CPU`
  : `${rtf.toFixed(1)}x slower than real time on a CPU`);

/** Fill the "Listen and compare" section from web/bench/results.json, if it exists. */
async function renderBenchmark() {
  const response = await fetch(BENCH + "results.json");
  if (!response.ok) return;
  const { systems, clips } = await response.json();
  const voices = Object.fromEntries(state.voices.map((voice) => [voice.id, voice]));

  const shortLabels = { hi: "Hindi", hinglish_roman: "Hinglish (Roman)", hinglish_mixed: "Hinglish (mixed)", en_in: "Indian English" };
  const errorColumns = Object.keys(BUCKETS).map((id) => [shortLabels[id], (s) => percent(s[`cer_${id}`])]);
  const similarityColumns = [["Trained voices", (s) => score(s.sim_seen)], ["New voices", (s) => score(s.sim_unseen)]];
  const columns = [...errorColumns, ...similarityColumns];
  const number = (text) => element("td", { className: "num", textContent: text });
  $("bench-summary").append(
    element("thead", {}, [
      element("tr", {}, [
        element("th", { rowSpan: 2, textContent: "Model" }),
        element("th", { colSpan: errorColumns.length, className: "num", textContent: "Characters heard wrong (lower is better)" }),
        element("th", { colSpan: similarityColumns.length, className: "num", textContent: "Voice similarity (higher is better)" }),
      ]),
      element("tr", {}, columns.map(([label]) => element("th", { className: "num", textContent: label }))),
    ]),
    element("tbody", {}, systems.map((system) => element("tr", {}, [
      element("td", {}, [
        system.url ? element("a", { href: system.url, textContent: system.name }) : system.name,
        element("div", { className: "sub", textContent: [system.size && `${system.size} parameters`, system.licence, speed(system.summary.rtf)].filter(Boolean).join(", ") }),
      ]),
      ...columns.map(([, value]) => number(value(system.summary))),
    ]))),
  );

  for (const [bucket, label] of Object.entries(BUCKETS)) {
    const group = element("details", { open: bucket === "hinglish_roman" }, [element("summary", { textContent: label })]);
    for (const clip of clips.filter((c) => c.bucket === bucket)) {
      const voice = voices[clip.voice];
      const takes = [];
      if (voice) {
        takes.push(element("div", { className: "take" }, [
          element("strong", { textContent: "Reference voice" }), voice.label,
          element("audio", { controls: true, preload: "none", src: VOICES + voice.file }),
        ]));
      }
      for (const system of systems) {
        const result = clip.scores[system.id] || {};
        const take = element("div", { className: "take" }, [
          element("strong", { textContent: system.name }),
          `error ${percent(result.cer)}, similarity ${score(result.sim)}`,
        ]);
        if (system.has_audio) {
          take.append(element("audio", { controls: true, preload: "none", src: `${BENCH}audio/${system.id}/${clip.id}.mp3` }));
        } else {
          take.append(element("div", { textContent: "audio not shared (licence)" }));
        }
        takes.push(take);
      }
      group.append(element("div", { className: "clip" }, [
        element("div", { className: "clip-text", lang: "hi", textContent: clip.text }),
        element("div", { className: "takes" }, takes),
      ]));
    }
    $("bench-clips").append(group);
  }
  $("benchmark").hidden = false;
}

async function start() {
  for (const id of ["steps", "guidance", "speed"]) {
    const show = () => { $(`${id}-value`).textContent = $(id).value; };
    $(id).addEventListener("input", show); show();
  }
  document.querySelectorAll("[data-example]").forEach((button) => {
    button.addEventListener("click", () => { $("text").value = button.dataset.example; });
  });
  try {
    state.voices = await (await fetch(VOICES + "voices.json")).json();
    for (const voice of state.voices) $("voice").add(new Option(voice.label, voice.id));
    $("voice").add(new Option("Upload or record your own voice", "upload"));
    $("voice").add(new Option("No reference (the model picks a voice)", "none"));
    renderBenchmark().catch((error) => console.error(error));
    $("voice").addEventListener("change", () => chooseVoice().catch((e) => setStatus(e.message)));
    $("upload").addEventListener("change", () => chooseVoice().catch((e) => setStatus(e.message)));
    await loadEverything();
    await chooseVoice();
    $("generate").addEventListener("click", generate);
    $("generate").disabled = false;
    setStatus(`Ready. Everything runs on this device${ort.env.wasm.numThreads > 1 ? ` (${ort.env.wasm.numThreads} threads)` : ""}.`);
  } catch (error) {
    console.error(error);
    setStatus(`Could not start: ${error.message}`);
  }
}

// Hooks for automated tests (tests/test_web.py).
self.voicemodel = { state, clone, loadFrontend, referenceMel, decodeAudio, alignTokens };
start();

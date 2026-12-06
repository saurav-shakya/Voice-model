// Drives the web demo in headless Chromium for scripts/check_web.py.
// usage: node web/check.mjs <page-url> <job.json> <out.f32>
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const [url, jobPath, outPath] = process.argv.slice(2);
const job = JSON.parse(readFileSync(jobPath, "utf8"));
const base64 = (path) => readFileSync(path).toString("base64");

const browser = await chromium.launch();
const page = await browser.newPage();
page.on("console", (message) => { if (message.type() === "error") console.error("page:", message.text()); });
page.on("pageerror", (error) => console.error("page error:", error.message));
await page.goto(url);
const statusText = () => (document.getElementById("status") || document.getElementById("boot") || {}).textContent || "";
await page.waitForFunction(`(${statusText})().match(/^(Ready|Could not)/)`, null, { timeout: 600_000 });
const status = await page.evaluate(statusText);
if (!status.startsWith("Ready")) { console.error(status); process.exit(1); }

const result = await page.evaluate(async ({ job, reference, noise }) => {
  const bytes = (b64) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
  const vm = self.voicemodel;
  const ref = reference ? { wav: await vm.decodeAudio(bytes(reference).buffer), text: job.ref_text } : null;
  const options = { steps: job.steps, guidance: job.guidance, speed: job.speed };
  if (noise) options.noise = new Float32Array(bytes(noise).buffer);
  const started = performance.now();
  const wav = await vm.clone(job.text, ref, options);
  const seconds = (performance.now() - started) / 1000;
  let binary = "";
  const raw = new Uint8Array(wav.buffer);
  for (let i = 0; i < raw.length; i += 32768) binary += String.fromCharCode(...raw.subarray(i, i + 32768));
  return { wav: btoa(binary), seconds, threads: ort.env.wasm.numThreads, frontend: vm.state.frontend(job.text, true) };
}, { job, reference: job.ref_wav ? base64(job.ref_wav) : null, noise: job.noise ? base64(job.noise) : null });

writeFileSync(outPath, Buffer.from(result.wav, "base64"));
if (job.screenshot) {
  await page.click("#generate");
  await page.waitForFunction(() => document.getElementById("status").textContent.startsWith("Made"), null, { timeout: 600_000 });
  await page.screenshot({ path: job.screenshot, fullPage: true });
}
console.log(JSON.stringify({ seconds: result.seconds, threads: result.threads, frontend: result.frontend, status: await page.textContent("#status") }));
await browser.close();

"""Gradio demo: type Hindi, Hinglish or Indian English and hear it in a cloned voice.

Runs locally (``python app/app.py``) and as a Hugging Face Space. The
checkpoint is taken from ``VOICEMODEL_CKPT`` (a local path, a Hugging Face
model repo id, or a URL).
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import gradio as gr
import torch

from voicemodel.audio import SAMPLE_RATE
from voicemodel.infer import Voice
from voicemodel.text import normalize, split_words, tag_words

CHECKPOINT = os.environ.get(
    "VOICEMODEL_CKPT",
    "https://github.com/saurav-shakya/Voice-model/raw/ccr-76fa8a32-q0u38u/checkpoints/cpu_small.pt")
EXAMPLES = [
    "नमस्ते, आप कैसे हैं? मुझे आपसे मिलकर बहुत खुशी हुई।",
    "kal subah meeting hai, please time pe aa jana.",
    "आपका account successfully verify हो गया है।",
    "Your order has been shipped and will reach you by Friday evening.",
    "Dr. Sharma ने ₹1,25,000 दिए, बाकी 21st March तक.",
]
TAG_LABELS = {1: "Hindi", 2: "English", 3: "Hindi (Roman)"}


def load_voice() -> Voice:
    if Path(CHECKPOINT).exists():
        return Voice.load(CHECKPOINT)
    if CHECKPOINT.startswith("http"):
        local = Path("model.pt")
        if not local.exists():
            urllib.request.urlretrieve(CHECKPOINT, local)
        return Voice.load(local)
    return Voice.from_pretrained(CHECKPOINT)


voice = load_voice()


def speak(text, reference, reference_text, speed, steps, guidance):
    if not text or not text.strip():
        raise gr.Error("Type something to say.")
    ref_wav = None
    if reference is not None:
        sr, data = reference
        wav = torch.from_numpy(data).float()
        wav = wav.mean(1) if wav.dim() == 2 else wav
        wav = wav / max(1.0, float(wav.abs().max()))  # int16 microphone input
        import torchaudio

        ref_wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    wav = voice.clone(text, ref_wav, reference_text or None, steps=int(steps), guidance=guidance, speed=speed)
    spoken = normalize(text)
    words = split_words(spoken)
    reading = [(w, TAG_LABELS.get(t)) for w, t in zip(words, tag_words(words))]
    return (SAMPLE_RATE, wav.numpy()), reading


with gr.Blocks(title="Voice model: Hindi, Hinglish, Indian English") as demo:
    gr.Markdown(
        "# Voice cloning for Hindi, Hinglish and Indian English\n"
        "Type text in Devanagari, Roman Hinglish, mixed script or English. Add a 5 to 10 second "
        "reference clip to clone a voice; its transcript is optional (with it the model continues from the recording, which is slower).\n\n"
        "Only clone voices you have permission to use.")
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(label="Text", lines=3, value=EXAMPLES[1])
            reference = gr.Audio(label="Reference voice (optional)", type="numpy")
            reference_text = gr.Textbox(label="What the reference says (optional)")
            with gr.Accordion("Settings", open=False):
                speed = gr.Slider(0.7, 1.4, 1.0, step=0.05, label="Speed")
                steps = gr.Slider(4, 32, 16, step=1, label="Sampling steps")
                guidance = gr.Slider(0.0, 4.0, 2.0, step=0.25, label="Guidance")
            button = gr.Button("Speak", variant="primary")
        with gr.Column():
            audio = gr.Audio(label="Output")
            reading = gr.HighlightedText(label="How the text was read (after normalisation)")
    gr.Examples(EXAMPLES, inputs=text)
    button.click(speak, [text, reference, reference_text, speed, steps, guidance], [audio, reading])

if __name__ == "__main__":
    demo.launch()

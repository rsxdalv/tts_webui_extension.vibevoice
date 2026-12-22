# VibeVoice-Realtime 0.5B for TTS WebUI

Microsoft's [VibeVoice-Realtime 0.5B](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B): a small, one-speaker,
English text-to-speech model (MIT). It is a separate package from the VibeVoice (1.5B / Large) extension in the root of
this repository, because it needs Microsoft's current code and an older `transformers`, and so a venv of its own.

## Install

In TTS WebUI, install "VibeVoice Realtime 0.5B" from the Extensions page. It gets its own venv. Outside the catalog,
the requirement is:

```
git+https://github.com/rsxdalv/tts_webui_extension.vibevoice@main#subdirectory=realtime
```

## What it does and does not do

- One speaker per generation, with preset voices. **No voice cloning**: Microsoft publishes the voices only as cached
  model states and does not publish the part of the model that would make new ones.
- English. The German, French, Italian, Japanese, Korean, Dutch, Polish, Portuguese and Spanish presets are Microsoft's
  untested experiments.
- Up to about 10 minutes of speech per generation.
- The whole text is generated before it plays: the page does not stream, although the model can.
- On the OpenAI-compatible API it is the model `vibevoice-realtime`; `voice` is a preset (`en-Emma_woman` or `Emma`).

## Downloads

On first use: the model (about 2 GB, Hugging Face), the tokenizer of `Qwen/Qwen2.5-0.5B` (a few MB), and the preset of
the chosen voice (2 to 7 MB, from Microsoft's GitHub repository, into `voices/vibevoice_realtime/`).

The presets are Python pickles. Each one is loaded only if it matches the sha256 recorded in `infer.py`.

## Measured

On a CPU (4 cores of an Intel Xeon at 2.1 GHz, Linux, torch 2.11): 6 s of speech in about 12 s, so roughly twice as
slow as real time, with up to 7.7 GB of memory while loading (5.8 GB afterwards). **Not run on a GPU, on macOS or on
Windows.**

## Without the app

```bash
python -m tts_webui_extension.vibevoice_realtime.infer "Hello there, how are you today?" --voice Emma --out hello.wav
```

## Tests

```bash
pip install -e .[test]
pytest tests
```

The tests need no model download.

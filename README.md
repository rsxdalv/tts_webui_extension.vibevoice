# Vibevoice

A template extension for TTS Generation WebUI.

## Description

This is a template extension. Replace this content with your extension's description.

## VibeVoice-Realtime 0.5B

The small one-speaker model is a separate package in [realtime/](realtime/), installed into its own venv.

## Installation

```bash
pip install git+https://github.com/yourusername/extension_vibevoice@main
```

## Usage

1. Install the extension
2. Restart TTS Generation WebUI
3. Navigate to the Vibevoice tab

## OpenAI-compatible API

`POST /v1/audio/speech` with model `vibevoice`:

```json
{
  "model": "vibevoice",
  "input": "Speaker 0: Did you finish the report?\nSpeaker 1: Yes, this morning.",
  "voice": "en-Alice_woman,en-Carter_man",
  "params": {
    "model_name": "microsoft/VibeVoice-1.5B",
    "cfg_scale": 1.3,
    "inference_steps": 10
  }
}
```

- `voice`: one sample per speaker (up to 4), comma-separated, from `voices/vibevoice`
  (subfolders work: `mine/bob.wav`). The file extension may be left out. Without
  `voice` the first sample is used. A fresh install has no samples: add your own, or
  use "Download Voices" on the VibeVoice page.
- `params.model_name`: `microsoft/VibeVoice-1.5B` (default, about 5.4 GB) or
  `rsxdalv/VibeVoice-Large` (about 18.7 GB). Clients that cannot send `params` get the
  default, which `VIBEVOICE_API_MODEL` in `.env.user` changes.
- `params.cfg_scale` (default 1.3) and `params.inference_steps` (default 10).
- The language follows the text. There is no language or temperature setting.

## Development

To run the extension standalone:

```bash
cd extension_vibevoice
python main.py
```

## License

MIT License

"""VibeVoice-Realtime 0.5B through Microsoft's ``vibevoice`` package: loading, voices, generation.

No gradio and no tts_webui in here, so it can be run and tested alone
(``python -m tts_webui_extension.vibevoice_realtime.infer "Hello there, how are you today?"``).

The model has one speaker per generation and cannot clone a voice: a voice is one of the presets Microsoft ships in its
repository (a cached prompt, ``demo/voices/streaming_model/*.pt``). The presets are not in the pip package, so the one
that is asked for is downloaded on first use, from the same commit as the code, and checked against its sha256.
"""

from __future__ import annotations

import copy
import hashlib
import io
import os
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODEL = "microsoft/VibeVoice-Realtime-0.5B"
MODEL_REVISION = "6bce5f06044837fe6d2c5d7a71a84f0416bd57e4"
# The commit of github.com/microsoft/VibeVoice that pyproject.toml installs.
CODE_REVISION = "16fb2cb1217c9934a886e1948ffb06120caa2df5"
VOICE_URL = f"https://raw.githubusercontent.com/microsoft/VibeVoice/{CODE_REVISION}/demo/voices/streaming_model/"
VOICES_DIR = os.path.join("voices", "vibevoice_realtime")
SAMPLE_RATE = 24000
DEVICES = ["auto", "cuda", "mps", "cpu"]
DEFAULT_VOICE = "en-Carter_man"

# name -> sha256 of <name>.pt at CODE_REVISION
VOICE_SHA256 = {
    "de-Spk0_man": "ba2c3e06c52ca02a851326d8a354188c8cafe4543c717d8beb8b64fe3466913a",
    "de-Spk1_woman": "11b4fa505f7d636af7047632793fe639b1e826d46fc6c00d64dacdcf0805ad72",
    "en-Carter_man": "a7bfdf1cd4939c22469bcfc6f427ae9c4467b3df46c2c14303a39c294cfc6897",
    "en-Davis_man": "67561d63bfa2153616e4c02fd967007c182593fc53738a6ad94bf5f84e8832ac",
    "en-Emma_woman": "75b15c481e0d848991f1789620aa9929c583ec2c5f701f8152362cf74498bbf8",
    "en-Frank_man": "acaa8f1a4f46a79f8f5660cfb7a3af06ef473389319df7debc07376fdc840e47",
    "en-Grace_woman": "5f0ef02a3f3cace04cf721608b65273879466bb15fe4044e46ec6842190f6bb1",
    "en-Mike_man": "afb64b580fbc6fab09af04572bbbd2b3906ff8ed35a28731a90b8681e47bdc89",
    "fr-Spk0_man": "64f12314f9df2348f0fd6cdbee9efb0f1ebfc286034560e207be5efc4108a368",
    "fr-Spk1_woman": "b1425e8b7fab2fb03d400ca23d672ca96dbbb6b7b000e52332117f2fece33077",
    "in-Samuel_man": "b6ec5e8cde4006aa3f26fde0422124f3296f83f5738b5b4506268855a305cb06",
    "it-Spk0_woman": "1a838184c0304802c696bac887d15a8143539fbb0b5371fe53de66059a010f3d",
    "it-Spk1_man": "349ce0d28e93ea8b1df55800527f3a8ba8a55bb9e88990841db1bc9ee424519a",
    "jp-Spk0_man": "4881286aa2fe14e65a800d64a7ae7cd0a7ccda53ff6de88a8d6590980c20e16d",
    "jp-Spk1_woman": "d7a3f5ca602912152c483516bc0198ea13765affd6fbf16fc1bed5e91e1cbbda",
    "kr-Spk0_woman": "c6d15b8d66f8c271655d000b5923cb33a9b564bf84484a82b10431dc1a2fafef",
    "kr-Spk1_man": "65514854c7ffc7080aba964cf40811822358b19397132ddaf9b3cdb168c394f3",
    "nl-Spk0_man": "70e9221ed11737e2b32af3ccfebb673bd1122f9f9ea8d357efd91e9f3b8e8f72",
    "nl-Spk1_woman": "76bfd3c13bb9d61760f6146c4eadc032e9d19ddecd4eed6832bc323a8cb5e8c5",
    "pl-Spk0_man": "6c06a9e251ab08ade328dfe16e01eb6f5ddc4ba9c66695a73e3aae8a919396bd",
    "pl-Spk1_woman": "4a30782a49635f0e60247529b4557cd39713fd158ce2f99bea2ac506bffe7427",
    "pt-Spk0_woman": "40f3a231e011f9c5e1eb4e852599751ce749439edceb36d0fa2bca952387f5a9",
    "pt-Spk1_man": "06a0052170a4ae5217931eb84318a6f86279439b536ad9780c724526d84148e5",
    "sp-Spk0_woman": "a8b2c54cfe9b46a711642a96cdcc49545140374ae769cc62cf89c593c38b13c0",
    "sp-Spk1_man": "9857e3c03334b1934d34dd3aed8b36cb1e6a09367e99c9e164cd3cd8f091edcb",
}

_PREFIXES = {
    "en": "English",
    "in": "Indian English",
    "de": "German",
    "fr": "French",
    "it": "Italian",
    "jp": "Japanese",
    "kr": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "sp": "Spanish",
}


def _label(name: str) -> str:
    prefix, rest = name.split("-", 1)
    speaker, gender = rest.rsplit("_", 1)
    experimental = "" if prefix in ("en", "in") else ", experimental"
    return f"{speaker} ({_PREFIXES[prefix]} {gender}{experimental})"


# (label, name), the English voices first
VOICES = [
    (_label(name), name)
    for name in sorted(VOICE_SHA256, key=lambda n: (not n.startswith("en-"), not n.startswith("in-"), n))
]

_lock = threading.Lock()


def resolve_voice(voice: str | None) -> str:
    """A preset name. ``en-Carter_man``, ``en-carter_man`` and ``Carter`` are the same voice."""
    wanted = (voice or "").strip().lower()
    if wanted.endswith(".pt"):
        wanted = wanted[:-3]
    if not wanted:
        return DEFAULT_VOICE
    for name in VOICE_SHA256:
        if wanted == name.lower():
            return name
    # the speaker's name alone, if only one preset has it (several languages have a Spk0)
    matches = [n for n in VOICE_SHA256 if wanted == n.split("-", 1)[1].rsplit("_", 1)[0].lower()]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"unknown voice {voice!r}. The model cannot clone a voice; pick a preset: {', '.join(n for _, n in VOICES)}"
    )


def voice_bytes(name: str) -> bytes:
    """The preset file of a voice, downloaded on first use. Only bytes that match the pinned checksum are returned."""
    digest = VOICE_SHA256[name]
    path = Path(VOICES_DIR) / f"{name}.pt"
    if path.is_file():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            return data
    print(f"Downloading the voice preset {name}...")
    with urllib.request.urlopen(VOICE_URL + f"{name}.pt", timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"the downloaded voice preset {name} does not match its checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(data)
    os.replace(partial, path)
    return data


def pick_device(device: str) -> str:
    import torch

    mps = getattr(torch.backends, "mps", None)
    has_mps = mps is not None and mps.is_available()
    if device in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "mps" if has_mps else "cpu"
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("there is no CUDA GPU here: pick cpu or auto")
    if device == "mps" and not has_mps:
        raise ValueError("MPS is not available here: pick cpu or auto")
    return device


@dataclass
class Engine:
    model: object
    processor: object
    device: str


def load(device: str = "auto") -> Engine:
    import torch
    from huggingface_hub import snapshot_download
    from transformers.utils import logging as hf_logging
    from vibevoice.modular.modeling_vibevoice_streaming_inference import (
        VibeVoiceStreamingForConditionalGenerationInference,
    )
    from vibevoice.processor.vibevoice_streaming_processor import (
        VibeVoiceStreamingProcessor,
    )

    device = pick_device(device)
    # The weights are stored in bfloat16. Only a GPU with it in hardware (Ampere or newer) keeps them that way; older
    # GPUs and the CPU get float32 (without hardware support bfloat16 ran about 5 times slower on the CPU).
    dtype = torch.float32
    if device == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False):
        dtype = torch.bfloat16
    path = snapshot_download(
        MODEL, revision=MODEL_REVISION, allow_patterns=["*.json", "*.safetensors"]
    )
    # Loads the tokenizer of Qwen/Qwen2.5-0.5B (a second, small download).
    processor = VibeVoiceStreamingProcessor.from_pretrained(path)
    # The published weights have no audio encoder (there is no voice cloning), so transformers would list hundreds of
    # "newly initialized" weights. Its warning is turned off and anything else that is missing is an error here.
    verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        model, info = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
            path, torch_dtype=dtype, attn_implementation="sdpa", output_loading_info=True
        )
    finally:
        hf_logging.set_verbosity(verbosity)
    missing = [k for k in info["missing_keys"] if not k.startswith("model.acoustic_tokenizer.encoder.")]
    if missing:
        raise RuntimeError(f"the model files lack {len(missing)} weights, for example {missing[0]}")
    model.to(device)
    model.eval()
    return Engine(model=model, processor=processor, device=device)


@dataclass
class Result:
    audio: "object"  # float32 numpy, mono, in [-1, 1]
    sample_rate: int
    seconds: float
    generate_seconds: float
    voice: str
    device: str
    truncated: bool


def synthesize(
    engine: Engine,
    text: str,
    voice: str = DEFAULT_VOICE,
    cfg_scale: float = 1.5,
    inference_steps: int = 5,
) -> Result:
    import time

    import numpy as np
    import torch

    # as Microsoft's demo: typographic quotes are read badly
    text = (text or "").replace("’", "'").replace("“", '"').replace("”", '"').strip()
    if not text:
        raise ValueError("no text")
    cfg_scale = float(cfg_scale)
    inference_steps = int(inference_steps)
    if not (1.0 <= cfg_scale <= 3.0):
        raise ValueError("cfg_scale must be between 1 and 3")
    if not (1 <= inference_steps <= 50):
        raise ValueError("inference_steps must be between 1 and 50")
    name = resolve_voice(voice)

    with _lock:
        # A preset is a pickle of cached model states. torch's weights_only loader refuses it (it holds a dict
        # subclass), so it is unpickled in full, which is safe only because voice_bytes checked the pinned sha256.
        prompt = torch.load(io.BytesIO(voice_bytes(name)), map_location=engine.device, weights_only=False)

        t0 = time.time()
        inputs = engine.processor.process_input_with_cached_prompt(
            text=text,
            cached_prompt=prompt,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        inputs = {k: v.to(engine.device) if torch.is_tensor(v) else v for k, v in inputs.items()}
        engine.model.set_ddpm_inference_steps(num_steps=inference_steps)
        outputs = engine.model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=cfg_scale,
            tokenizer=engine.processor.tokenizer,
            generation_config={"do_sample": False},
            verbose=False,
            show_progress_bar=False,
            all_prefilled_outputs=copy.deepcopy(prompt),  # generate() grows the caches in it
        )

    speech = outputs.speech_outputs[0] if outputs.speech_outputs else None
    if speech is None:
        raise RuntimeError("the model produced no audio (is the text only punctuation?)")
    audio = speech.float().cpu().numpy().astype(np.float32).reshape(-1)
    audio = np.clip(audio, -1.0, 1.0)
    reached = outputs.reach_max_step_sample
    return Result(
        audio=audio,
        sample_rate=SAMPLE_RATE,
        seconds=len(audio) / SAMPLE_RATE,
        generate_seconds=time.time() - t0,
        voice=name,
        device=engine.device,
        truncated=bool(reached is not None and reached.any()),
    )


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="VibeVoice-Realtime 0.5B without the app: text in, a wav out")
    ap.add_argument("text")
    ap.add_argument("--voice", default=DEFAULT_VOICE, help="a preset, for example en-Emma_woman")
    ap.add_argument("--device", default="auto", choices=DEVICES)
    ap.add_argument("--cfg-scale", type=float, default=1.5)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out", default="vibevoice_realtime.wav")
    a = ap.parse_args(argv)

    from scipy.io import wavfile

    r = synthesize(load(a.device), a.text, a.voice, a.cfg_scale, a.steps)
    wavfile.write(a.out, r.sample_rate, r.audio)
    print(
        f"{a.out}: {r.seconds:.2f} s of audio at {r.sample_rate} Hz in {r.generate_seconds:.1f} s "
        f"(voice={r.voice}, device={r.device})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

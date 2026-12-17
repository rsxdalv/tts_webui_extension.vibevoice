import os

MODEL_NAME = "vibevoice"
VOICES_DIR = os.path.join("voices", "vibevoice")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")


def _list_voices() -> list[str]:
    if not os.path.isdir(VOICES_DIR):
        return []
    return sorted(
        f for f in os.listdir(VOICES_DIR) if f.lower().endswith(AUDIO_EXTENSIONS)
    )


def _resolve_voices(voice: str | None) -> list[str]:
    """`voice` is a file name in voices/vibevoice; a comma list selects several speakers."""
    voices = _list_voices()
    names = [v.strip() for v in (voice or "").split(",") if v.strip()]
    if not names:
        names = voices[:1]
    if not names:
        raise ValueError(f"No voices found in {VOICES_DIR}")
    resolved = []
    for name in names:
        match = next((v for v in voices if v == name or os.path.splitext(v)[0] == name), None)
        if match is None:
            raise ValueError(f"Voice '{name}' not found in {VOICES_DIR}")
        resolved.append(os.path.join(VOICES_DIR, match))
    return resolved[:4]


def _make_tts_fn():
    def tts_fn(
        model: str, text: str, voice: str | None, speed: float | None, params: dict
    ) -> dict:
        import numpy as np
        from tts_webui_extension.vibevoice.backend_api import get_instance

        paths = _resolve_voices(voice)
        instance = get_instance("rsxdalv/VibeVoice-Large")
        if getattr(instance, "model", None) is None:
            instance.load_model()

        samples = [instance.read_audio(p) for p in paths]
        if any(len(s) == 0 for s in samples):
            raise ValueError("Failed to read a voice file")

        lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
        script = "\n".join(
            l if l.startswith("Speaker ") and ":" in l
            else f"Speaker {i % len(paths)}: {l}"
            for i, l in enumerate(lines)
        )

        inputs = instance.processor(
            text=[script],
            voice_samples=[samples],
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        instance.model.set_ddpm_inference_steps(
            num_steps=int(params.get("inference_steps", 10))
        )
        outputs = instance.model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=float(params.get("cfg_scale", 1.3)),
            tokenizer=instance.processor.tokenizer,
            generation_config={"do_sample": False},
            verbose=False,
            refresh_negative=True,
        )
        audio = outputs.speech_outputs[0].float().cpu().numpy().astype(np.float32)
        return {"audio_out": (24000, audio.squeeze())}

    return tts_fn


def register():
    try:
        if os.environ.get("OPENAI_PROXY_HOST"):
            register_unsafe_outprocess()
        else:
            register_unsafe_inprocess()
    except Exception as e:
        print(f"Error registering VibeVoice API adapter: {e}")
        print("VibeVoice will not be available on the OpenAI API.")


def register_unsafe_inprocess():
    from tts_webui_extension.openai_tts_api.services.tts_adapter_registry import (
        register_tts_adapter,
    )

    register_tts_adapter(MODEL_NAME, _make_tts_fn())


def register_unsafe_outprocess():
    from tts_webui_extension.openai_tts_api.harness import setup_oai_server

    setup_oai_server(
        tts_fn=_make_tts_fn(),
        get_voices_fn=lambda model: _list_voices(),
        model=MODEL_NAME,
    )

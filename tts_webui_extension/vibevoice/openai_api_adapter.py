import os

MODEL_NAME = "vibevoice"
MODEL_15B = "microsoft/VibeVoice-1.5B"
MODEL_LARGE = "rsxdalv/VibeVoice-Large"
# params.model_name values that mean "not chosen": the sillytavern-tts-webui
# extension sends one of these Chatterbox options with every request.
UNSET_MODEL_NAMES = (None, "", "just_a_placeholder", "multilingual")
VOICES_DIR = os.path.join("voices", "vibevoice")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac")


def _resolve_model(name: str | None) -> str:
    """A full repository id or its last part; unset means VIBEVOICE_API_MODEL, then 1.5B."""
    if name in UNSET_MODEL_NAMES:
        name = os.environ.get("VIBEVOICE_API_MODEL") or MODEL_15B
    for model in (MODEL_15B, MODEL_LARGE):
        if str(name).lower() in (model.lower(), model.split("/")[1].lower()):
            return model
    raise ValueError(
        f"Unknown VibeVoice model '{name}': use {MODEL_15B} or {MODEL_LARGE}"
    )


def _list_voices() -> list[str]:
    """Audio files under voices/vibevoice, subfolders included, as relative paths."""
    return sorted(
        os.path.relpath(os.path.join(root, f), VOICES_DIR).replace(os.sep, "/")
        for root, _, files in os.walk(VOICES_DIR)
        for f in files
        if f.lower().endswith(AUDIO_EXTENSIONS)
    )


def _voice_choices() -> list[dict]:
    return [{"label": os.path.splitext(v)[0], "value": v} for v in _list_voices()]


def _resolve_voices(voice: str | None) -> list[str]:
    """`voice` is a file in voices/vibevoice; a comma list selects several speakers.

    The extension and the leading "voices/vibevoice/" may be left out.
    """
    voices = _list_voices()
    names = [v.strip() for v in (voice or "").split(",") if v.strip()]
    if not names:
        names = voices[:1]
    if not names:
        raise ValueError(
            f"No voices found in {VOICES_DIR}: add a voice sample there, or use "
            "'Download Voices' on the VibeVoice page"
        )
    resolved = []
    for name in names:
        wanted = name.replace("\\", "/").removeprefix("./")
        wanted = wanted.removeprefix("voices/vibevoice/")
        match = next(
            (v for v in voices if wanted in (v, os.path.splitext(v)[0])), None
        )
        if match is None:
            raise ValueError(f"Voice '{name}' not found in {VOICES_DIR}")
        resolved.append(os.path.join(VOICES_DIR, match))
    return resolved[:4]


def _load_instance(model_name: str):
    from tts_webui.utils.manage_model_state import get_current_model
    from tts_webui.utils.torch_clear_memory import torch_clear_memory
    from tts_webui_extension.vibevoice.backend_api import get_instance, get_instance_15

    # The same instances the two VibeVoice tabs use.
    if model_name == MODEL_LARGE:
        get, other_namespace = get_instance, "vibevoice-1.5"
    else:
        get, other_namespace = get_instance_15, "vibevoice"
    # Only one of the two models fits on most cards.
    other = get_current_model(other_namespace)
    if getattr(other, "model", None) is not None:
        other.model = None
        torch_clear_memory()
    instance = get(model_name)
    if getattr(instance, "model", None) is None:
        instance.load_model()
    return instance


def _make_tts_fn():
    def tts_fn(
        model: str, text: str, voice: str | None, speed: float | None, params: dict
    ) -> dict:
        from tts_webui_extension.vibevoice.backend_api import convert_to_16_bit_wav

        model_name = _resolve_model(params.get("model_name"))
        cfg_scale = float(params.get("cfg_scale", 1.3))
        inference_steps = int(params.get("inference_steps", 10))
        paths = _resolve_voices(voice)
        instance = _load_instance(model_name)
        print(
            f"VibeVoice API: {model_name}, voices {paths}, "
            f"cfg_scale {cfg_scale}, inference_steps {inference_steps}"
        )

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
        instance.model.set_ddpm_inference_steps(num_steps=inference_steps)
        outputs = instance.model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=cfg_scale,
            tokenizer=instance.processor.tokenizer,
            generation_config={"do_sample": False},
            verbose=False,
            refresh_negative=True,
        )
        # 16-bit PCM: streaming players (sillytavern-tts-webui) cannot play float WAV.
        audio = convert_to_16_bit_wav(outputs.speech_outputs[0].float())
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
    from tts_webui_extension.openai_tts_api.services.voice_service import (
        register_voice_getter,
    )

    register_tts_adapter(MODEL_NAME, _make_tts_fn())
    register_voice_getter(MODEL_NAME, _voice_choices)


def register_unsafe_outprocess():
    from tts_webui_extension.openai_tts_api.harness import setup_oai_server

    setup_oai_server(
        tts_fn=_make_tts_fn(),
        get_voices_fn=lambda model: _voice_choices(),
        model=MODEL_NAME,
    )

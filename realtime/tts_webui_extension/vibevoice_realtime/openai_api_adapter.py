"""VibeVoice-Realtime on the tts-webui OpenAI-compatible API, served by this engine's own process.

tts-webui starts the engine with OPENAI_PROXY_HOST set to the API it should register with. ``register()`` (called from
``extension__tts_generation_webui``) then starts a small OpenAI-compatible server in this process through the harness of
the OpenAI TTS API extension and registers the model ``vibevoice-realtime`` with that API, which forwards the requests
here. Without OPENAI_PROXY_HOST nothing happens.

``voice`` is a preset such as en-Carter_man (or just Carter); the model cannot use a voice sample. ``speed`` is not
supported by the model and is ignored. Extra fields in the request go to the page's parameters (cfg_scale,
inference_steps, device).
"""

import os

MODEL = "vibevoice-realtime"


def _tts_fn(model: str, text: str, voice, speed, params: dict) -> bytes:
    from tts_webui_extension.openai_tts_api.harness import result_to_wav

    from . import infer
    from .main import tts

    params = dict(params or {})
    params.pop("text", None)
    params.pop("voice", None)
    return result_to_wav(tts(text=text, voice=voice or infer.DEFAULT_VOICE, **params))


def _voices_fn(model: str) -> list:
    from . import infer

    return [{"value": value, "label": label} for label, value in infer.VOICES]


def register():
    if not os.environ.get("OPENAI_PROXY_HOST"):
        return
    try:
        from tts_webui_extension.openai_tts_api.harness import setup_oai_server

        # host is passed on purpose: older harness releases default to 0.0.0.0, which would
        # serve this model, without a key, to every device on the network.
        setup_oai_server(tts_fn=_tts_fn, get_voices_fn=_voices_fn, model=MODEL, host="127.0.0.1")
    except Exception as e:
        print(f"Error registering the VibeVoice Realtime API adapter: {e}")
        print("VibeVoice Realtime will not be available on the OpenAI API.")

"""VibeVoice-Realtime 0.5B in TTS WebUI: the Gradio page (the engine's route is ``/vibevoice_realtime_generate``) and the
call behind it.

The model code is in ``infer.py``; this file is the app's side: decorators (seed, wav, metadata, history), the model
state the Unload button uses, and the OpenAI API adapter's registration.
"""

from __future__ import annotations

import gradio as gr

from tts_webui.decorators.decorator_add_base_filename import decorator_add_base_filename
from tts_webui.decorators.decorator_add_date import decorator_add_date
from tts_webui.decorators.decorator_add_model_type import decorator_add_model_type
from tts_webui.decorators.decorator_apply_torch_seed import decorator_apply_torch_seed
from tts_webui.decorators.decorator_log_generation import decorator_log_generation
from tts_webui.decorators.decorator_save_metadata import decorator_save_metadata
from tts_webui.decorators.decorator_save_wav import decorator_save_wav
from tts_webui.decorators.gradio_dict_decorator import dictionarize
from tts_webui.decorators.log_function_time import log_function_time
from tts_webui.extensions_loader.decorator_extensions import (
    decorator_extension_inner,
    decorator_extension_outer,
)
from tts_webui.utils.list_dir_models import unload_model_button
from tts_webui.utils.manage_model_state import manage_model_state
from tts_webui.utils.randomize_seed import randomize_seed_ui

from . import infer

NAMESPACE = "vibevoice_realtime"

NOTICE = (
    "**VibeVoice-Realtime 0.5B** (Microsoft, MIT). One speaker, English. The first run downloads the model (about 2 GB). "
    "A voice is one of Microsoft's presets; **it cannot clone a voice**. The voices of other languages are Microsoft's "
    "experiments and may sound wrong. For several speakers or your own voice sample use the VibeVoice (1.5B / Large) "
    "extension."
)


def extension__tts_generation_webui():
    ui()

    from .openai_api_adapter import register

    register()

    return {
        "package_name": "tts_webui_extension.vibevoice_realtime",
        "name": "VibeVoice Realtime 0.5B",
        "requirements": "git+https://github.com/rsxdalv/tts_webui_extension.vibevoice@main#subdirectory=realtime",
        "description": "Microsoft's small one-speaker English VibeVoice model with preset voices. No cloning.",
        "extension_type": "interface",
        "extension_class": "text-to-speech",
        "author": "Microsoft",
        "extension_author": "rsxdalv",
        "license": "MIT",
        "website": "https://github.com/microsoft/VibeVoice",
        "extension_website": "https://github.com/rsxdalv/tts_webui_extension.vibevoice/tree/main/realtime",
        "extension_platform_version": "0.0.1",
    }


@manage_model_state(NAMESPACE)
def get_model(device):
    return infer.load(device)


def tts(
    text,
    voice=infer.DEFAULT_VOICE,
    cfg_scale=1.5,
    inference_steps=5,
    device="auto",
    **kwargs,
):
    """Text to speech. Returns {"audio_out": (sample_rate, float32 mono array), ...}."""
    try:
        name = infer.resolve_voice(voice)  # before the model is loaded: a wrong name is said at once
        engine = get_model(device or "auto")
        result = infer.synthesize(engine, text, name, cfg_scale, inference_steps)
    except ValueError as e:  # what the user can fix: said as it is
        raise gr.Error(str(e)) from e
    if result.truncated:
        gr.Warning("The text was longer than the model can speak in one go (about 10 minutes): the end is missing.")
    return {
        "audio_out": (result.sample_rate, result.audio),
        "voice": result.voice,
        "seconds": round(result.seconds, 2),
        "generate_seconds": round(result.generate_seconds, 2),
        "device": result.device,
        "truncated": result.truncated,
    }


@decorator_extension_outer
@decorator_apply_torch_seed
@decorator_save_metadata
@decorator_save_wav
@decorator_add_model_type("vibevoice_realtime")
@decorator_add_base_filename
@decorator_add_date
@decorator_log_generation
@decorator_extension_inner
@log_function_time
def tts_decorated(*args, **kwargs):
    return tts(*args, **kwargs)


def ui():
    gr.Markdown("# VibeVoice Realtime")
    gr.Markdown(NOTICE)
    with gr.Row():
        with gr.Column():
            text = gr.Textbox(
                lines=5,
                label="Text",
                value="VibeVoice Realtime is a small model that reads English text with one of Microsoft's preset voices.",
                info="Very short texts (three words or fewer) can come out wrong. Write code and symbols out in words.",
            )
            voice = gr.Dropdown(infer.VOICES, value=infer.DEFAULT_VOICE, label="Voice")
            generate_btn = gr.Button("Generate", variant="primary")
        with gr.Column():
            cfg_scale = gr.Slider(1, 3, value=1.5, step=0.1, label="CFG scale (guidance strength)")
            inference_steps = gr.Slider(1, 50, value=5, step=1, label="Diffusion steps (more is slower)")
            device = gr.Dropdown(infer.DEVICES, value="auto", label="Device")
            seed, randomize_seed_callback = randomize_seed_ui()
            unload_model_button(NAMESPACE)
    audio_out = gr.Audio(label="Generated audio", type="numpy")

    generate_btn.click(**randomize_seed_callback).then(
        **dictionarize(
            fn=tts_decorated,
            inputs={
                text: "text",
                voice: "voice",
                cfg_scale: "cfg_scale",
                inference_steps: "inference_steps",
                device: "device",
                seed: "seed",
            },
            outputs={
                "audio_out": audio_out,
                "metadata": gr.JSON(visible=False),
                "folder_root": gr.Textbox(visible=False),
            },
        ),
        api_name="vibevoice_realtime_generate",
    )


if __name__ == "__main__":
    with gr.Blocks() as demo:
        ui()
    demo.launch()

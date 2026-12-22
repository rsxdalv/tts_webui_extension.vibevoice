"""What can be checked without the model: the voices, their checksums, the argument checks."""

import io

import pytest

from tts_webui_extension.vibevoice_realtime import infer


def test_voices_list_english_first_and_every_preset():
    names = [name for _, name in infer.VOICES]
    assert sorted(names) == sorted(infer.VOICE_SHA256)
    assert names[:6] == [n for n in names if n.startswith("en-")]
    assert infer.DEFAULT_VOICE in names
    assert dict((n, label) for label, n in infer.VOICES)["de-Spk0_man"] == "Spk0 (German man, experimental)"
    assert all(len(digest) == 64 for digest in infer.VOICE_SHA256.values())


@pytest.mark.parametrize("given", ["en-Emma_woman", "en-emma_woman", "Emma", "emma", "en-Emma_woman.pt", " Emma "])
def test_resolve_voice(given):
    assert infer.resolve_voice(given) == "en-Emma_woman"


def test_resolve_voice_default():
    assert infer.resolve_voice("") == infer.DEFAULT_VOICE
    assert infer.resolve_voice(None) == infer.DEFAULT_VOICE


@pytest.mark.parametrize("given", ["alloy", "Spk0", "../../etc/passwd", "C:\\voice.wav", "my_voice.wav"])
def test_resolve_voice_refuses_what_is_not_a_preset(given):
    with pytest.raises(ValueError, match="cannot clone"):
        infer.resolve_voice(given)


def _fake_download(monkeypatch, data):
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(infer.urllib.request, "urlopen", urlopen)
    return calls


def test_voice_bytes_downloads_once_and_keeps_the_file(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "VOICES_DIR", str(tmp_path))
    monkeypatch.setitem(infer.VOICE_SHA256, "en-Emma_woman", infer.hashlib.sha256(b"voice").hexdigest())
    calls = _fake_download(monkeypatch, b"voice")
    assert infer.voice_bytes("en-Emma_woman") == b"voice"
    assert infer.voice_bytes("en-Emma_woman") == b"voice"
    assert calls == [infer.VOICE_URL + "en-Emma_woman.pt"]
    assert infer.CODE_REVISION in calls[0]


def test_voice_bytes_never_returns_what_does_not_match(tmp_path, monkeypatch):
    monkeypatch.setattr(infer, "VOICES_DIR", str(tmp_path))
    (tmp_path / "en-Emma_woman.pt").write_bytes(b"tampered")
    _fake_download(monkeypatch, b"tampered too")
    with pytest.raises(RuntimeError, match="checksum"):
        infer.voice_bytes("en-Emma_woman")
    assert (tmp_path / "en-Emma_woman.pt").read_bytes() == b"tampered"


def test_code_revision_is_the_one_pyproject_installs():
    from pathlib import Path

    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    assert f"microsoft/VibeVoice@{infer.CODE_REVISION}" in pyproject.read_text()


@pytest.mark.parametrize(
    "kwargs",
    [dict(text="  "), dict(text="hi", cfg_scale=0.5), dict(text="hi", inference_steps=0), dict(text="hi", voice="alloy")],
)
def test_synthesize_checks_its_arguments_before_using_the_model(kwargs):
    pytest.importorskip("torch")
    with pytest.raises(ValueError):
        infer.synthesize(None, **kwargs)


def test_pick_device_refuses_an_unknown_device():
    pytest.importorskip("torch")
    with pytest.raises(ValueError):
        infer.pick_device("tpu")

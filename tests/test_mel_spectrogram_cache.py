import importlib.util
from pathlib import Path

import torch

_MODULE_PATH = Path(__file__).resolve().parents[1] / "backends" / "trt" / "pipeline" / "audio_processing.py"
_spec = importlib.util.spec_from_file_location("w80b_audio_processing", _MODULE_PATH)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


def test_mel_basis_cache_tracks_n_mels():
    waveform = torch.randn(1, 4000)

    wide = _module.mel_spectrogram(waveform, num_mels=80)
    narrow = _module.mel_spectrogram(waveform, num_mels=40)

    assert wide.shape[1] == 80
    assert narrow.shape[1] == 40


def test_hann_window_cache_tracks_win_size():
    waveform = torch.randn(1, 4000)

    short_window = _module.mel_spectrogram(waveform, win_size=512)
    long_window = _module.mel_spectrogram(waveform, win_size=1024)

    assert short_window.shape == long_window.shape

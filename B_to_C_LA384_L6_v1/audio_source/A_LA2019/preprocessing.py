"""Waveform loading, resampling, deterministic evaluation cropping and zero padding."""
from math import gcd

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


def load_audio(path, target_sr=16000):
    if not isinstance(target_sr, int) or target_sr <= 0:
        raise ValueError('target_sr must be a positive integer')
    waveform, sr = sf.read(path, dtype='float32', always_2d=True)
    if not len(waveform):
        raise ValueError(f'empty audio: {path}')
    if not np.isfinite(waveform).all():
        raise ValueError(f'nonfinite audio: {path}')
    waveform = waveform.mean(axis=1)
    if sr != target_sr:
        factor = gcd(sr, target_sr)
        waveform = resample_poly(waveform, target_sr // factor, sr // factor)
    return np.asarray(waveform, dtype=np.float32)


def prepare_audio(waveform, max_samples=None, training=False, rng=None):
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError('waveform must be finite nonempty mono audio')
    if max_samples is None:
        return waveform, len(waveform)
    if not isinstance(max_samples, int) or max_samples <= 0:
        raise ValueError('max_samples must be a positive integer or None')
    valid_length = min(len(waveform), max_samples)
    if len(waveform) > max_samples:
        if training:
            if rng is None:
                raise ValueError('training crop requires explicit rng')
            start = int(rng.integers(len(waveform) - max_samples + 1))
        else:
            start = (len(waveform) - max_samples) // 2
        waveform = waveform[start:start + max_samples]
    else:
        waveform = np.pad(waveform, (0, max_samples - len(waveform)))
    return waveform, valid_length

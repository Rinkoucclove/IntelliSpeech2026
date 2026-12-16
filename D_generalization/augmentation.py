import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

RATE = 16000
CODECS = {'mp3': ('libmp3lame', '.mp3'), 'aac': ('aac', '.m4a'),
          'opus': ('libopus', '.opus')}


def ffmpeg(args, data=None):
    return subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
                           '-threads', '1', *args], input=data, capture_output=True,
                          check=True, timeout=60).stdout


def raw_input():
    return ['-f', 'f32le', '-ar', str(RATE), '-ac', '1', '-i', 'pipe:0']


def checked(audio):
    if len(audio) < 400 or not np.isfinite(audio).all():
        raise ValueError('Audio is too short or has nonfinite samples')
    return audio


def codec_roundtrip(waveform, codec, kbps):
    encoder, suffix = CODECS[codec]
    with tempfile.TemporaryDirectory() as tmp:
        compressed = str(Path(tmp) / ('audio' + suffix))
        payload = waveform.astype('<f4', copy=False).tobytes()
        ffmpeg([*raw_input(), '-c:a', encoder, '-b:a', f'{kbps}k', compressed], payload)
        decoded = ffmpeg(['-i', compressed, '-ar', str(RATE), '-ac', '1',
                          '-f', 'f32le', 'pipe:1'])
    audio = checked(np.frombuffer(decoded, dtype='<f4').copy())
    return audio[:len(waveform)], len(decoded) // 4


def filtered(waveform, filters):
    payload = waveform.astype('<f4', copy=False).tobytes()
    decoded = ffmpeg([*raw_input(), '-af', filters, '-ar', str(RATE), '-ac', '1',
                      '-f', 'f32le', 'pipe:1'], payload)
    return checked(np.frombuffer(decoded, dtype='<f4').copy())


def stable_rng(*parts):
    digest = hashlib.sha256('|'.join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], 'big'))


def rms(waveform):
    return float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))


def white_noise(waveform, snr_db, rng):
    noise = rng.standard_normal(waveform.shape)
    mixed = waveform + noise * (rms(waveform) / (rms(noise) * 10 ** (snr_db / 20)))
    return (mixed / max(1.0, float(np.max(np.abs(mixed))))).astype(np.float32)


def transform(waveform, condition, sample_id, seed=42):
    if condition == 'clean':
        return waveform, len(waveform)
    kind, param = condition.split('_', 1)
    if kind in CODECS:
        return codec_roundtrip(waveform, kind, int(param))
    if kind == 'resample':
        audio = filtered(waveform, f'aresample={int(param)},aresample={RATE}')
    elif kind == 'noise':
        audio = white_noise(waveform, int(param), stable_rng(seed, sample_id, 'noise'))
    elif condition == 'channel_telephone':
        audio = filtered(waveform, 'highpass=f=300,lowpass=f=3400')
    else:
        raise ValueError(f'Unknown condition {condition}')
    return audio, len(audio)


CONDITIONS = ('clean', 'mp3_16', 'mp3_32', 'aac_16', 'aac_32', 'opus_16', 'opus_32',
              'resample_8000', 'resample_12000', 'noise_20', 'noise_10', 'channel_telephone')

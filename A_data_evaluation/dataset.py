"""NumPy samples and a PyTorch-compatible Dataset/DataLoader interface."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from manifest import read_manifest, resolve_audio, validate_rows
from preprocessing import load_audio, prepare_audio


class AudioDataset:
    """Use set_epoch(epoch) before each training epoch for reproducible new crops.

    PyTorch DataLoader accepts this map-style class without requiring inheritance.
    With persistent_workers=True, worker copies do not observe set_epoch changes;
    use persistent_workers=False (default) when random cropping across epochs.
    """
    def __init__(self, manifest, roots, split=None, max_samples=None, training=False, seed=0, target_sr=16000):
        rows = read_manifest(manifest) if isinstance(manifest, (str, Path)) else validate_rows(manifest)
        self.rows = [r for r in rows if split is None or r['split'] == split]
        if not self.rows:
            raise ValueError('no samples for requested split')
        if training and any(r['split'] != 'train' for r in self.rows):
            raise ValueError('training crops are restricted to train split')
        if max_samples is not None and (not isinstance(max_samples, int) or max_samples <= 0):
            raise ValueError('max_samples must be positive')
        self.roots, self.max_samples, self.training = roots, max_samples, training
        self.seed, self.target_sr, self.epoch = seed, target_sr, 0

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        row = self.rows[index]
        seed = int.from_bytes(sha256(f'{self.seed}:{self.epoch}:{row["sample_id"]}'.encode()).digest()[:8], 'big')
        waveform, length = prepare_audio(load_audio(resolve_audio(row, self.roots), self.target_sr),
                                         self.max_samples, self.training, np.random.default_rng(seed))
        return {'waveform': waveform, 'length': length, 'label': row['label'], 'metadata': dict(row)}


def collate_audio(batch, as_torch=True):
    if not batch:
        raise ValueError('cannot collate empty batch')
    waveform = np.zeros((len(batch), max(len(x['waveform']) for x in batch)), dtype=np.float32)
    for i, item in enumerate(batch):
        waveform[i, :len(item['waveform'])] = item['waveform']
    lengths = np.array([x['length'] for x in batch], dtype=np.int64)
    result = {'waveform': waveform, 'label': np.array([x['label'] for x in batch], dtype=np.int64),
              'lengths': lengths, 'attention_mask': np.arange(waveform.shape[1])[None, :] < lengths[:, None]}
    if as_torch:
        import torch
        result = {k: torch.from_numpy(v) for k, v in result.items()}
    result['metadata'] = [x['metadata'] for x in batch]
    return result

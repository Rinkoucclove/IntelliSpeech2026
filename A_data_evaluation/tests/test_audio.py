import importlib

import numpy as np
import pytest
import soundfile as sf


def api(name):
    assert importlib.util.find_spec(name), f'{name} 尚未实现'
    return importlib.import_module(name)


def test_real_stereo_flac_resampling(tmp_path):
    p = api('preprocessing')
    path = tmp_path / 'stereo.flac'
    sf.write(path, np.full((800, 2), [.2, .6]), 8000)
    x = p.load_audio(path)
    assert x.dtype == np.float32
    assert x.shape == (1600,)
    assert np.mean(x[100:-100]) == pytest.approx(.4, abs=1e-3)


def test_fixed_length_crop_and_padding():
    p = api('preprocessing')
    x, length = p.prepare_audio(np.arange(10, dtype=np.float32), 4)
    np.testing.assert_array_equal(x, [3, 4, 5, 6])
    assert length == 4
    x, length = p.prepare_audio(np.array([.1, .2], dtype=np.float32), 4)
    np.testing.assert_allclose(x, [.1, .2, 0, 0])
    assert length == 2
    a, _ = p.prepare_audio(np.arange(100, dtype=np.float32), 8, training=True, rng=np.random.default_rng(42))
    b, _ = p.prepare_audio(np.arange(100, dtype=np.float32), 8, training=True, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(a, b)


def test_empty_nonfinite_and_bad_options(tmp_path):
    p = api('preprocessing')
    sf.write(tmp_path / 'empty.wav', np.empty(0), 16000)
    with pytest.raises(ValueError, match='empty'):
        p.load_audio(tmp_path / 'empty.wav')
    with pytest.raises(ValueError):
        p.prepare_audio(np.array([np.nan]), 3)
    with pytest.raises(ValueError):
        p.prepare_audio(np.ones(10), 0)


def test_dataset_and_real_dataloader(tmp_path):
    d = api('dataset')
    m = api('manifest')
    import torch
    from torch.utils.data import DataLoader
    rows = []
    for i, n in enumerate([200, 400]):
        sf.write(tmp_path / f'{i}.wav', np.full(n, .2), 16000)
        rows.append({'sample_id': f'x:{i}', 'utterance_id': str(i), 'root_key': 'x', 'path': f'{i}.wav',
                     'label': i, 'dataset': 'x', 'track': 'demo', 'split': 'test'})
    m.write_manifest(rows, tmp_path / 'm.csv')
    ds = d.AudioDataset(tmp_path / 'm.csv', {'x': tmp_path}, split='test')
    batch = next(iter(DataLoader(ds, batch_size=2, collate_fn=d.collate_audio)))
    assert batch['waveform'].shape == (2, 400)
    assert batch['waveform'].dtype == torch.float32
    assert batch['label'].tolist() == [0, 1]
    assert batch['lengths'].tolist() == [200, 400]
    assert batch['attention_mask'].sum(1).tolist() == [200, 400]
    assert batch['metadata'][0]['sample_id'] == 'x:0'
    assert batch['waveform'][0, 200:].abs().sum().item() == 0
    with pytest.raises(ValueError):
        d.AudioDataset(tmp_path / 'm.csv', {'x': tmp_path}, split='test', training=True)
    fixed = d.AudioDataset(tmp_path / 'm.csv', {'x': tmp_path}, split='test', max_samples=800)
    numpy_batch = d.collate_audio([fixed[0], fixed[1]], as_torch=False)
    assert numpy_batch['waveform'].shape == (2, 800)
    assert numpy_batch['attention_mask'].sum(1).tolist() == [200, 400]

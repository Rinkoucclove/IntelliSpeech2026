


import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model

from common import B, C, MODEL, REVISION, RESULTS, audio_path, la384, read_csv, write_json
from C_to_D_LA384 import Detector
from C_to_D_LA384.c_cached_dataset import CachedLA384Dataset

RATE = 16000


def read_audio(path):
    audio, rate = sf.read(path, dtype='float32', always_2d=True)
    if rate != RATE:
        raise ValueError(f'Expected {RATE} Hz at {path}, got {rate}')
    return audio.mean(axis=1)


class Inference:
    def __init__(self, heads=('mean_mlp',), model_path=MODEL, device='auto', threads=4):
        torch.set_num_threads(threads)
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.processor = AutoFeatureExtractor.from_pretrained(str(model_path), local_files_only=True)
        self.encoder, status = Wav2Vec2Model.from_pretrained(
            str(model_path), local_files_only=True, output_loading_info=True, attn_implementation='eager')
        for key in ('missing_keys', 'mismatched_keys', 'error_msgs'):
            if status.get(key):
                raise RuntimeError(f'Incomplete checkpoint: {status}')
        if any(not key.startswith(('quantizer.', 'project_hid.', 'project_q.'))
               for key in status.get('unexpected_keys', [])):
            raise RuntimeError(f'Unexpected checkpoint weights: {status}')
        if len(self.encoder.encoder.layers) != 12 or self.encoder.config.hidden_size != 768:
            raise ValueError('Expected Wav2Vec2 base')
        # In eval mode, the sixth layer output is independent of subsequent layers.
        self.encoder.encoder.layers = self.encoder.encoder.layers[:6]
        self.encoder = self.encoder.eval().requires_grad_(False).to(self.device)
        self.heads = {head: Detector(head=head).to(self.device) for head in heads}

    @torch.inference_mode()
    def features(self, waveform):
        if waveform.ndim != 1 or len(waveform) < 400 or not np.isfinite(waveform).all():
            raise ValueError('Expected finite mono audio with at least 400 samples')
        inputs = self.processor(waveform, sampling_rate=RATE, return_tensors='pt')
        return self.encoder(inputs.input_values.to(self.device)).last_hidden_state

    @torch.inference_mode()
    def score(self, features, windows=False):
        mask = torch.ones(features.shape[:2], dtype=torch.bool, device=self.device)
        output = {}
        for head, detector in self.heads.items():
            logits = detector(features, mask)
            result = {'score': (logits[0, 1] - logits[0, 0]).item(),
                      'probability': logits.softmax(dim=1)[0, 1].item()}
            if windows and head == 'segment_linear':
                scores, valid = detector.segment_scores(features, mask)
                result['windows'] = scores[0, valid[0]].tolist()
            output[head] = result
        return output


def verify_live(model):
    cached = CachedLA384Dataset(package_dir=B, model='wav2vec2', split='test')
    rows = la384('test')
    expected = {r['sample_id']: float(r['score'])
                for r in read_csv(C / 'results/evaluation/test_predictions.csv')}
    checks = []
    for index in (0, 8, 24, 63, 95):
        row = rows[index]
        item = cached[index]
        assert item['sample_id'] == row['sample_id']
        f = model.features(read_audio(audio_path(row)))
        ref = item['features']
        score = model.score(f)['mean_mlp']['score']
        torch.testing.assert_close(f[0].cpu(), ref, atol=0.003, rtol=0.003)
        error = abs(score - expected[row['sample_id']])
        if error > 0.001:
            raise ValueError(f'Clean score mismatch for {row["sample_id"]}: {error}')
        checks.append({'sample_id': row['sample_id'], 'frames': len(ref),
                       'max_feature_abs_diff': (f[0].cpu() - ref).abs().max().item(),
                       'score_abs_diff': error})
    return checks


if __name__ == '__main__':
    model = Inference()
    checks = verify_live(model)
    write_json(RESULTS / 'encoder_parity.json', {'revision': REVISION, 'device': str(model.device),
                                                  'torch': torch.__version__, 'checks': checks})
    print(checks, flush=True)

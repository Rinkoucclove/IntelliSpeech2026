import argparse

import numpy as np

from augmentation import rms, stable_rng
from common import FIELDS, RESULTS, audio_path, la384, summarize, write_csv, write_json
from inference import Inference, RATE, read_audio

HEADS = ('mean_linear', 'segment_linear')
RATIOS = (0.10, 0.25, 0.50)


def splice(host, donor, start, length, donor_position):
    donor_start = round((len(donor) - length) * donor_position)
    piece = donor[donor_start:donor_start + length].copy()
    reference = host[start:start + length]
    gain = min(4.0, rms(reference) / max(rms(piece), 1e-6))
    transition = min(round(0.01 * RATE), length // 2)
    envelope = np.ones(length, dtype=np.float32)
    envelope[:transition] = np.linspace(0, 1, transition, dtype=np.float32)
    envelope[-transition:] = envelope[:transition][::-1]
    result = host.copy()
    result[start:start + length] = (1 - envelope) * reference + envelope * piece * gain
    return result, donor_start, gain


def build_hosts(rows, waveforms, seed):
    real = [r for r in rows if r['label'] == '0']
    fake = [r for r in rows if r['label'] == '1']
    pairs = []
    for host in real:
        sid = host['sample_id']
        length = len(waveforms[sid])
        def closest(candidates):
            allowed = [r for r in candidates if r['sample_id'] != sid and
                       len(waveforms[r['sample_id']]) >= round(length * max(RATIOS))]
            return min(allowed, key=lambda r: (r['speaker_id'] != host['speaker_id'],
                       abs(len(waveforms[r['sample_id']]) - length), r['sample_id']))
        rng = stable_rng(seed, sid, 'edit')
        pairs.append((host, closest(real), closest(fake), *rng.uniform(0.25, 0.75, 2)))
    return pairs


def main():
    parser = argparse.ArgumentParser(description='Local spoof replacement versus real-splice controls')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    encoder = Inference(HEADS, device=args.device, threads=args.threads)
    rows = la384('test')
    waveforms = {r['sample_id']: read_audio(audio_path(r)) for r in rows}
    pairs = build_hosts(rows, waveforms, args.seed)
    predictions, windows, summaries = [], [], []
    for ratio in RATIOS:
        condition = f'edit_{round(ratio * 100)}pct'
        current = []
        for host, real, fake, position, donor_position in pairs:
            sid = host['sample_id']
            wave = waveforms[sid]
            length = round(len(wave) * ratio)
            start = round((len(wave) - length) * position)
            for donor in (real, fake):
                did = donor['sample_id']
                edited, donor_start, gain = splice(wave, waveforms[did], start, length, donor_position)
                synthetic_id = f'{condition}:{sid}:{donor["label"]}'
                meta = {'sample_id': synthetic_id, 'host_id': sid, 'donor_id': did,
                        'label': donor['label'], 'condition': condition, 'ratio': ratio,
                        'start_sample': start, 'end_sample': start + length, 'donor_start': donor_start,
                        'gain': gain, 'host_samples': len(wave),
                        'same_speaker_id': host['speaker_id'] == donor['speaker_id'],
                        'same_source_id': host['source_id'] == donor['source_id']}
                f = encoder.features(edited)
                for head, pred in encoder.score(f, windows=True).items():
                    window_scores = pred.pop('windows', [])
                    current.append({**meta, 'head': head, **pred})
                    for index, score in enumerate(window_scores):
                        first, end = index * 50, min((index + 1) * 50, f.shape[1])
                        window_start, window_end = first * 320, (end - 1) * 320 + 400
                        windows.append({'sample_id': synthetic_id, 'label': donor['label'],
                                        'condition': condition, 'start_frame': first, 'end_frame': end,
                                        'start_sample': window_start, 'end_sample': window_end,
                                        'overlaps_edit': window_start < start + length and window_end > start,
                                        'score': score})
        predictions.extend(current)
        pred_path = RESULTS / 'local_edit_predictions.csv'
        for head in HEADS:
            subset = [r for r in current if r['head'] == head]
            result = summarize(subset, 'local_edit', condition, head=head, predictions=pred_path)
            summaries.append(result)
            print(f"{condition} {head}: EER {result['eer_percent']:.2f}%, AUC {result['auc']:.4f}", flush=True)
    write_csv(pred_path, predictions)
    write_csv(RESULTS / 'local_edit_windows.csv', windows)
    write_csv(RESULTS / 'local_edit_summary.csv', summaries, FIELDS)
    write_json(RESULTS / 'local_edit_protocol.json', {'seed': args.seed, 'rate': RATE,
               'ratios': RATIOS, 'hosts': len(pairs), 'crossfade_ms': 10,
               'controls': 'Same host, position, fraction and splice procedure with bona fide donor.',
               'selection': 'Prefer same speaker ID, then nearest duration and stable ID. '
                            'Donors may repeat. The LA384 test set has no verified aligned real-spoof pairs.'})


if __name__ == '__main__':
    main()

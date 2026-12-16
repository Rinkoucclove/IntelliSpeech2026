"""Generate SYNTHETIC format fixtures and verify the full A-module handoff.

No downloaded speech, no model training, no research performance claim.
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from audit import audit_manifest
from dataset import AudioDataset, collate_audio
from manifest import build_manifest, load_config, write_manifest
from metrics import evaluate_predictions
from split_protocol import generator_split


def run_demo(output_dir, use_torch=True):
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    counter = 0

    def audio(path, sr=16000):
        nonlocal counter
        counter += 1
        n = 900 + counter * 7
        waveform = .15 * np.sin(2 * np.pi * (200 + counter * 9) * np.arange(n) / sr)
        waveform += np.random.default_rng(counter).normal(0, .002, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, waveform, sr)

    sources = []
    root = output / 'synthetic_audio'
    root.mkdir(exist_ok=True)
    for partition in ['train', 'dev', 'eval']:
        lines = []
        for label, key in [(0, 'bonafide'), (1, 'spoof')]:
            uid = f'LA_{partition}_{label}'
            lines.append(f'S_{partition}_{label} {uid} - {"A01" if label else "-"} {key}')
            audio(root / 'asv19' / partition / 'flac' / (uid + '.flac'))
        protocol = f'asv19/{partition}/keys.txt'
        (root / protocol).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        sources.append(dict(type='asvspoof2019', root_key='demo', track='LA', partition=partition,
                            protocol=protocol, audio_dir=f'asv19/{partition}/flac'))
    for track in ['LA', 'DF']:
        lines = []
        for subset in ['eval', 'progress', 'hidden']:
            for label, key in [(0, 'bonafide'), (1, 'spoof')]:
                uid = f'{track}_{subset}_{label}'
                attack = 'A14' if label else '-'
                line = f'S21_{track}_{subset}_{label} {uid} {"none" if track == "LA" else "nocodec"} '
                line += f'{"loc_tx" if track == "LA" else "asvspoof"} {attack} {key} notrim {subset}'
                if track == 'DF':
                    line += f' {"traditional_vocoder" if label else "bonafide"} - - - -'
                lines.append(line)
                audio(root / 'asv21' / track / 'flac' / (uid + '.flac'))
        protocol = f'asv21/{track}/keys.txt'
        (root / protocol).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        sources.append(dict(type='asvspoof2021', root_key='demo', track=track,
                            protocol=protocol, audio_dir=f'asv21/{track}/flac'))
    directories = []
    for generator in ['bonafide', 'g1', 'g2', 'g3']:
        directory = f'wavefake/{generator}'
        for i in range(30):
            audio(root / directory / f'LJ001-{i:04d}.wav', sr=22050)
        directories.append(dict(name=generator, audio_dir=directory, label='bonafide' if generator == 'bonafide' else 'spoof',
                                generator=generator, source_corpus='synthetic_ljspeech',
                                source_pattern=r'(LJ\d+-\d+)', speaker_id='synthetic_single_speaker', codec='PCM'))
    sources.append(dict(type='wavefake', root_key='demo', directories=directories))
    config = dict(data_kind='synthetic', roots={'demo': 'synthetic_audio'}, sources=sources)
    (output / 'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    config, roots = load_config(output / 'config.json')
    rows = build_manifest(config, output)
    write_manifest(rows, output / 'data_manifest.csv')
    dataset = AudioDataset(rows, roots, split='test')
    if use_torch:
        from torch.utils.data import DataLoader
        batch = next(iter(DataLoader(dataset, batch_size=4, collate_fn=collate_audio, num_workers=0)))
    else:
        batch = collate_audio([dataset[i] for i in range(min(4, len(dataset)))], as_torch=False)
    wavefake = [r for r in rows if r['dataset'] == 'wavefake']
    write_manifest(wavefake, output / 'wavefake.csv')
    protocol = dict(train_generators=['g1'], val_generators=['g2'], test_generators=['g3'], seed=42)
    (output / 'split.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
    split_rows = generator_split(wavefake, **protocol)
    write_manifest(split_rows, output / 'wavefake_split.csv')
    selected = [r for r in rows if r['split'] == 'test']
    predictions = [dict(sample_id=r['sample_id'], score=.9 if r['label'] else .1,
                        probability=.9 if r['label'] else .1) for r in reversed(selected)]
    with (output / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['sample_id', 'score', 'probability'])
        writer.writeheader()
        writer.writerows(predictions)
    report = dict(synthetic_only=True, formal_datasets_verified=False,
                  explanation='Tone/noise fixtures and invented scores verify software only; not speech or model performance.',
                  adapters=['asvspoof2019', 'asvspoof2021_LA', 'asvspoof2021_DF', 'wavefake'],
                  n_samples=len(rows), batch_shape=list(batch['waveform'].shape), used_pytorch=use_torch,
                  audit=audit_manifest(rows, roots),
                  custom_split_audit=audit_manifest(split_rows, roots, require_source_disjoint=True, require_generator_disjoint=True),
                  custom_split_retained=len(split_rows), custom_split_excluded=len(wavefake) - len(split_rows),
                  metrics=evaluate_predictions(selected, predictions))
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='examples/synthetic')
    parser.add_argument('--numpy-only', action='store_true', help='Do not require optional PyTorch')
    args = parser.parse_args()
    report = run_demo(args.output_dir, use_torch=not args.numpy_only)
    print(json.dumps({k: report[k] for k in ['synthetic_only', 'formal_datasets_verified', 'n_samples', 'batch_shape', 'used_pytorch']}))
    raise SystemExit(0 if report['audit']['ok'] and report['custom_split_audit']['ok'] else 1)

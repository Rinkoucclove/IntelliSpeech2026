"""Unified, portable audio manifest and official-protocol adapters.

CLI: python manifest.py --config configs/local.json --output data_manifest.csv
"""
import argparse
import csv
import json
from pathlib import Path
import re

FIELDS = ('sample_id utterance_id root_key path label dataset track subset split '
          'speaker_id generator attack_id codec source_id source_corpus transmission '
          'trim vocoder_type protocol_raw').split()
LABELS = {'bonafide': 0, 'spoof': 1}
SPLITS = {'train', 'val', 'test', 'unassigned'}


def validate_rows(rows):
    """Validate at the CSV boundary; return normalized copies, preserving extras."""
    normalized, seen = [], set()
    if not rows:
        raise ValueError('manifest is empty')
    for row in rows:
        r = {k: row.get(k, '') for k in FIELDS} | dict(row)
        for key in ('sample_id', 'root_key', 'path', 'dataset', 'track', 'split'):
            if not isinstance(r[key], str) or not r[key].strip():
                raise ValueError(f'{key} must be nonempty: {r.get("sample_id")}')
        if str(r['label']) not in {'0', '1'}:
            raise ValueError(f'invalid label: {r["label"]!r}')
        r['label'] = int(r['label'])
        if r['split'] not in SPLITS:
            raise ValueError(f'invalid split: {r["split"]}')
        if r['sample_id'] in seen:
            raise ValueError(f'duplicate sample_id: {r["sample_id"]}')
        seen.add(r['sample_id'])
        if Path(r['path']).is_absolute() or '..' in Path(r['path']).parts:
            raise ValueError('audio path must be relative to its root without ..')
        for key, value in r.items():
            if key != 'label' and not isinstance(value, str):
                raise ValueError(f'{key} metadata must be a string')
        normalized.append(r)
    return normalized


def read_manifest(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return validate_rows(list(csv.DictReader(f)))


def write_manifest(rows, path):
    rows = validate_rows(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = FIELDS + sorted(set().union(*(r.keys() for r in rows)) - set(FIELDS))
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    roots = {k: (path.parent / Path(v).expanduser()).resolve() for k, v in config['roots'].items()}
    return config, roots


def resolve_audio(row, roots):
    if row['root_key'] not in roots:
        raise ValueError(f'root_key not configured: {row["root_key"]}')
    return Path(roots[row['root_key']]) / row['path']


def build_manifest(config, base_dir=Path('.')):
    """Build from explicit source specs. Protocol paths are relative to source root.

    ASVspoof source_id is never inferred from its utterance ID. Optional
    source_map CSV has utterance_id,source_id columns (globally namespaced IDs).
    """
    roots = {k: (Path(base_dir) / Path(v).expanduser()).resolve() for k, v in config['roots'].items()}
    rows = []
    for source in config['sources']:
        kind = source['type']
        if kind not in {'asvspoof2019', 'asvspoof2021', 'wavefake'}:
            raise ValueError(f'unsupported source type: {kind}')
        root_key = source['root_key']
        root = roots[root_key]
        entries = source['directories'] if kind == 'wavefake' else [source]
        source_rows = []
        for entry in entries:
            mapping = {}
            if entry.get('source_map'):
                with (root / entry['source_map']).open(encoding='utf-8-sig', newline='') as f:
                    for record in csv.DictReader(f):
                        if record['utterance_id'] in mapping:
                            raise ValueError('duplicate utterance_id in source_map')
                        if not record['source_id'].strip():
                            raise ValueError('source_map contains empty source_id')
                        mapping[record['utterance_id']] = record['source_id']
            if kind == 'wavefake':
                directory = root / entry['audio_dir']
                if not directory.is_dir():
                    raise ValueError(f'WaveFake directory missing: {directory}')
                files = sorted(p for p in directory.rglob('*') if p.suffix.lower() in {'.wav', '.flac'} and p.is_file())
                if not files:
                    raise ValueError(f'WaveFake directory has no audio: {directory}')
                for path in files:
                    label = LABELS[entry['label']]
                    if label and not entry.get('generator'):
                        raise ValueError('spoof directory requires generator')
                    source_id = mapping.get(path.stem, '')
                    if entry.get('source_pattern') and path.stem not in mapping:
                        match = re.fullmatch(entry['source_pattern'], path.stem)
                        if not match or match.lastindex != 1:
                            raise ValueError(f'source_pattern must match with one capture group: {path.name}')
                        source_id = entry['source_corpus'] + ':' + match.group(1)
                    source_rows.append(dict(
                        sample_id=f'wavefake:{entry["name"]}:{path.relative_to(directory).as_posix()}',
                        utterance_id=path.stem, root_key=root_key, path=path.relative_to(root).as_posix(),
                        label=label, dataset='wavefake', track='wavefake', subset=entry.get('source_corpus', ''),
                        split=source.get('split', 'unassigned'), speaker_id=entry.get('speaker_id', ''),
                        generator=entry['generator'] if label else 'bonafide', codec=entry.get('codec', 'unknown'),
                        source_id=source_id, source_corpus=entry.get('source_corpus', '')))
                continue
            track = source.get('track', 'LA')
            if track not in ({'LA'} if kind == 'asvspoof2019' else {'LA', 'DF'}):
                raise ValueError('supported tracks: 2019 LA, 2021 LA/DF')
            for number, line in enumerate((root / source['protocol']).read_text(encoding='utf-8-sig').splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != (5 if kind == 'asvspoof2019' else (8 if track == 'LA' else 13)):
                    raise ValueError(f'protocol column count at line {number}: {line}')
                speaker, utterance = parts[:2]
                if kind == 'asvspoof2019':
                    attack, key = parts[3:5]
                    if parts[2] != '-':
                        raise ValueError(f'invalid 2019 placeholder at line {number}')
                    subset = source['partition']
                    if subset not in {'train', 'dev', 'eval'}:
                        raise ValueError(f'invalid 2019 partition: {subset}')
                    split = {'train': 'train', 'dev': 'val', 'eval': 'test'}[subset]
                    codec, transmission, corpus, trim, vocoder = 'unknown', '', '', '', ''
                else:
                    codec, channel, attack, key, trim, subset = parts[2:8]
                    codecs = {'none', 'alaw', 'pstn', 'g722', 'ulaw', 'gsm', 'opus'} if track == 'LA' else {
                        'nocodec', 'low_mp3', 'high_mp3', 'low_m4a', 'high_m4a', 'low_ogg', 'high_ogg', 'mp3m4a', 'oggm4a'}
                    channels = {'-', 'ita_tx', 'sin_tx', 'loc_tx', 'mad_tx'} if track == 'LA' else {'asvspoof', 'vcc2018', 'vcc2020'}
                    if codec not in codecs or channel not in channels or trim not in {'trim', 'notrim', 'only_speech'}:
                        raise ValueError(f'invalid 2021 metadata column values at line {number}: {line}')
                    if subset not in {'eval', 'progress', 'hidden'}:
                        raise ValueError(f'invalid 2021 subset at line {number}: {subset}')
                    transmission, corpus = (channel, '') if track == 'LA' else ('', channel)
                    vocoder = parts[8] if track == 'DF' else ''
                    split = 'test'
                if key not in LABELS:
                    raise ValueError(f'invalid label at line {number}: {key}')
                attack_pattern = r'(?:A[0-9]{2}|(?:HUB|SPO)-[A-Z][0-9]{2}|Task[12]-team[0-9]{2})' if kind == 'asvspoof2021' and track == 'DF' else r'A[0-9]{2}'
                bona_attacks = {'-', 'bonafide'} if kind == 'asvspoof2021' and track == 'LA' else {'-'}
                if (key == 'bonafide' and attack not in bona_attacks) or (key == 'spoof' and not re.fullmatch(attack_pattern, attack)):
                    raise ValueError(f'attack/label mismatch at line {number}: {attack} / {key}')
                if kind == 'asvspoof2021' and subset not in source.get('subsets', ['eval']):
                    continue
                source_rows.append(dict(
                    sample_id=f'{kind}:{track}:{utterance}', utterance_id=utterance, root_key=root_key,
                    path=(Path(source['audio_dir']) / (utterance + '.flac')).as_posix(),
                    label=LABELS[key], dataset=kind, track=track, subset=subset, split=split,
                    speaker_id=(corpus or 'asvspoof') + ':' + speaker,
                    generator=(corpus or 'asvspoof') + ':' + attack if key == 'spoof' else 'bonafide',
                    attack_id=attack, codec=codec, source_id=mapping.get(utterance, ''), source_corpus=corpus,
                    transmission=transmission, trim=trim, vocoder_type=vocoder, protocol_raw=line))
        if not source_rows:
            raise ValueError(f'source has no selected samples: {kind}')
        if kind == 'wavefake' and {r['label'] for r in source_rows} != {0, 1}:
            raise ValueError('WaveFake requires both bonafide reference and spoof audio directories')
        rows.extend(dict(r, data_kind=config.get('data_kind', 'real_unverified')) for r in source_rows)
    return validate_rows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config, _ = load_config(args.config)
    rows = build_manifest(config, Path(args.config).resolve().parent)
    write_manifest(rows, args.output)
    print(json.dumps({'samples': len(rows), 'output': args.output}, ensure_ascii=False))

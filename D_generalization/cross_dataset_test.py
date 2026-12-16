import argparse
import csv
import hashlib
import io
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from common import FIELDS, RESULTS, ROOT, audio_path, la384, summarize, write_csv, write_json

EXTERNAL = ROOT / 'external'


def keys_for_row(row):
    audio, vc = (row.get(k, '-').strip() for k in ('VCTK_ID', 'VC_source_VCTK_ID'))
    vcc, vcc_vc = (row.get(k, '-').strip() for k in ('VCC_ID', 'VC_source_VCC_ID'))
    text = ' '.join(row.get('TTS_text', '-').casefold().split())
    keys = {f'vctk:{key}' for key in (audio, vc) if key not in ('', '-')}
    keys.update(f'vcc:{key}' for key in (vcc, vcc_vc) if key not in ('', '-'))
    if text not in ('', '-'):
        keys.add('text:' + hashlib.sha256(text.encode()).hexdigest())
    return keys


def mapping(track):
    with tarfile.open(EXTERNAL / 'source_mapping.tar.gz') as archive:
        names = [f'ASVspoof2021_{track}_VCTK_MetaInfo.tsv']
        if track == 'DF':
            names.append('ASVspoof2021_DF_VCC_MetaInfo.tsv')
        result = {}
        for name in names:
            with io.TextIOWrapper(archive.extractfile(name), encoding='utf-8-sig') as stream:
                for row in csv.DictReader(stream, delimiter='\t'):
                    keys = keys_for_row(row)
                    if keys:
                        result.setdefault(row['ASVspoof_ID'], set()).update(keys)
        with io.TextIOWrapper(archive.extractfile('ASVspoof2019_LA_VCTK_MetaInfo.tsv'),
                              encoding='utf-8-sig') as stream:
            ids = {r['utterance_id'] for r in la384() if r['split'] in ('train', 'val')}
            earlier = {r['ASVspoof_ID']: keys_for_row(r) for r in csv.DictReader(stream, delimiter='\t')
                       if r['ASVspoof_ID'] in ids}
        if set(earlier) != ids or not all(earlier.values()):
            raise ValueError('Official mapping does not cover all training/validation sources')
    return result, set.union(*earlier.values()), ids


def evaluation_metadata(track):
    with tarfile.open(EXTERNAL / f'{track}-keys-full.tar.gz') as archive:
        data = archive.extractfile(f'keys/{track}/CM/trial_metadata.txt')
        rows = {}
        for line in data:
            parts = line.decode().split()
            speaker, utt, codec = parts[:3]
            if track == 'LA':
                channel, attack, label, trim, subset = parts[3:8]
                corpus = 'VCTK'
            else:
                corpus, attack, label, trim, subset = parts[3:8]
                channel = ''
            if subset != 'eval':
                continue
            if utt in rows or label not in ('bonafide', 'spoof'):
                raise ValueError(f'Invalid or duplicate evaluation label for {utt}')
            rows[utt] = {'sample_id': f'asvspoof2021:{track}:{utt}', 'utterance_id': utt,
                         'speaker_id': speaker, 'label': int(label == 'spoof'), 'codec': codec,
                         'channel': channel, 'attack_id': attack, 'trim': trim, 'corpus': corpus}
        return rows


def load_audio(track, archive_path=None, max_files=None):
    if archive_path is None:
        from fetch_archive_prefix import CHUNK, URLS
        chunks = []
        for index in range(99):
            path = EXTERNAL / f'{track}-prefix-{index:02}.chunk'
            if not path.is_file() or path.stat().st_size != CHUNK:
                break
            chunks.append(path.read_bytes())
        if not chunks:
            raise FileNotFoundError(f'No official archives or archive prefixes for {track}')
        stream = io.BytesIO(b''.join(chunks))
        scope = {'archive': URLS[track], 'archive_scope': 'contiguous_prefix',
                 'prefix_bytes': sum(map(len, chunks)),
                 'prefix_sha256': hashlib.sha256(stream.getbuffer()).hexdigest()}
    else:
        stream = Path(archive_path).open('rb')
        scope = {'archive': str(archive_path), 'archive_scope': 'local_archive'}
    audio = {}
    with stream:
        try:
            with tarfile.open(fileobj=stream, mode='r|gz') as archive:
                for item in archive:
                    if item.isfile() and item.name.lower().endswith('.flac'):
                        uid = Path(item.name).stem
                        if uid in audio:
                            raise ValueError(f'Duplicate audio: {uid}')
                        payload = archive.extractfile(item).read()
                        if len(payload) != item.size:
                            raise tarfile.ReadError('unexpected end of data')
                        audio[uid] = payload
                        if max_files is not None and len(audio) >= max_files:
                            scope['archive_scope'] += '_file_limit'
                            break
        except (EOFError, tarfile.ReadError) as error:
            if archive_path is not None or 'end of data' not in str(error).lower():
                raise
    return audio, scope


def select(track, audio, seed, per_class):
    meta = evaluation_metadata(track)
    source_map, earlier_keys, earlier_ids = mapping(track)
    eligible, counts = [], Counter()
    for uid in audio:
        if uid not in meta:
            counts['outside_official_eval'] += 1
        elif uid not in source_map:
            counts['missing_source_mapping'] += 1
        elif uid in earlier_ids or source_map[uid] & earlier_keys:
            counts['overlap_train_dev'] += 1
        else:
            eligible.append(uid)
    counts['eligible'] = len(eligible)
    candidates = defaultdict(list)
    for uid in sorted(eligible, key=lambda value: hashlib.sha256(f'{seed}:{value}'.encode()).digest()):
        candidates[meta[uid]['label']].append(uid)
    # Require the same codec counts for both labels, with one clip per known source.
    queues = {label: defaultdict(list) for label in (0, 1)}
    for label, ids in candidates.items():
        for uid in ids:
            queues[label][meta[uid]['codec']].append(uid)
    selected = {0: [], 1: []}
    codec_counts = Counter()
    used_keys = set()
    common_codecs = set(queues[0]) & set(queues[1])
    for _ in range(per_class):
        for codec in sorted(common_codecs, key=lambda name: (codec_counts[name], name)):
            real = next((uid for uid in queues[0][codec] if not source_map[uid] & used_keys), None)
            if real is None:
                continue
            blocked = used_keys | source_map[real]
            fake = next((uid for uid in queues[1][codec] if not source_map[uid] & blocked), None)
            if fake is None:
                continue
            selected[0].append(real)
            selected[1].append(fake)
            used_keys = blocked | source_map[fake]
            codec_counts[codec] += 1
            break
        else:
            break
    picked = {uid: {**meta[uid], 'source_keys': '|'.join(sorted(source_map[uid]))}
              for ids in selected.values() for uid in ids}
    counts['selected'] = len(picked)
    return picked, dict(counts), len(earlier_keys)


def main():
    parser = argparse.ArgumentParser(description='ASVspoof2019 LA384 to official ASVspoof2021')
    parser.add_argument('--track', choices=('LA', 'DF'), required=True)
    parser.add_argument('--archive', type=Path, help='Use a complete official tar.gz instead of the archive prefix')
    parser.add_argument('--max-files', type=int, default=1000,
                        help='Maximum number of FLAC files examined from the start of the archive')
    parser.add_argument('--per-class', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    from inference import Inference, RATE, read_audio, verify_live
    from augmentation import checked, ffmpeg
    import numpy as np

    track = args.track
    audio, scope = load_audio(track, args.archive, args.max_files)
    picked, counts, num_earlier_keys = select(track, audio, args.seed, args.per_class)
    if not picked:
        raise ValueError(f'No balanced pair found in {len(audio)} clips: {counts}')
    known_pcm = {hashlib.sha256(read_audio(audio_path(row)).tobytes()).digest()
                 for row in la384() if row['split'] in ('train', 'val')}
    encoder = Inference(device=args.device, threads=args.threads)
    verify_live(encoder)
    scores = []
    for uid, row in picked.items():
        pcm = ffmpeg(['-xerror', '-f', 'flac', '-i', 'pipe:0', '-ar', str(RATE),
                      '-ac', '1', '-f', 'f32le', 'pipe:1'], audio[uid])
        wave = checked(np.frombuffer(pcm, dtype='<f4').copy())
        digest = hashlib.sha256(wave.tobytes()).digest()
        if digest in known_pcm:
            raise ValueError(f'Decoded PCM duplicates a selected or training/validation clip: {uid}')
        known_pcm.add(digest)
        pred = encoder.score(encoder.features(wave))['mean_mlp']
        scores.append({**row, **pred, 'sample_rate': RATE, 'samples': len(wave)})
    prefix = RESULTS / f'cross_dataset_{track.lower()}'
    path = prefix.with_name(prefix.name + '_predictions.csv')
    write_csv(path, scores)
    dataset = f'ASVspoof2021-{track}-subset'
    results = [summarize(scores, 'cross_dataset', 'overall', dataset=dataset, predictions=path)]
    for codec in sorted({r['codec'] for r in scores}):
        items = [r for r in scores if r['codec'] == codec]
        if len({r['label'] for r in items}) == 2:
            results.append(summarize(items, 'cross_dataset', codec, dataset=dataset, predictions=path))
    write_csv(prefix.with_name(prefix.name + '_summary.csv'), results, FIELDS)
    write_json(prefix.with_name(prefix.name + '_audit.json'), dict(scope, audio_entries=len(audio),
               seed=args.seed, requested_per_class=args.per_class, exclusions=counts,
               sampling='One clip per mapped source. Equal counts for both labels in each codec.',
               unique_train_dev_source_keys=num_earlier_keys, decoded_pcm_overlap=0,
               codec_counts={str(label): dict(Counter(r['codec'] for r in scores if r['label'] == label))
                             for label in (0, 1)}))
    print(track, scope['archive_scope'], counts, results[0], flush=True)


if __name__ == '__main__':
    main()

"""Audit metadata, audio validity, duplicate content and cross-split leakage.

CLI exits 1 for errors; official speaker/source overlaps are warnings unless
an explicit disjointness requirement is requested. Warnings still need review.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from manifest import load_config, read_manifest, resolve_audio, validate_rows


def audit_manifest(rows, roots, check_audio=True, require_source_disjoint=False, require_generator_disjoint=False):
    rows = validate_rows(rows)
    issues, warnings = [], []
    groups = {field: defaultdict(list) for field in ('path', 'source_id', 'speaker_id', 'generator', 'pcm_hash')}
    rates, duration_sum, durations = Counter(), 0., []
    decoded_cache = {}
    for r in rows:
        path = resolve_audio(r, roots).resolve()
        groups['path'][str(path)].append(r)
        for field in ('source_id', 'speaker_id', 'generator'):
            if r[field] and (field != 'generator' or r['label'] == 1):
                groups[field][r[field]].append(r)
        if not check_audio:
            continue
        if not path.is_file():
            issues.append(dict(code='missing_file', sample_id=r['sample_id'], path=str(path)))
            continue
        if path not in decoded_cache:
            # Catch decoder errors only at the audit boundary so a bad file is
            # recorded and the rest of a potentially large corpus is still checked.
            try:
                audio, sr = sf.read(path, dtype='float32', always_2d=True)
            except (sf.LibsndfileError, OSError) as exc:
                issues.append(dict(code='unreadable_audio', sample_id=r['sample_id'], detail=str(exc)))
                decoded_cache[path] = None
                continue
            if not len(audio) or not np.isfinite(audio).all():
                issues.append(dict(code='invalid_audio', sample_id=r['sample_id']))
                decoded_cache[path] = None
                continue
            decoded_cache[path] = (len(audio) / sr, sr,
                                   sha256(str(sr).encode() + str(audio.shape).encode() + audio.tobytes()).hexdigest())
        if decoded_cache[path] is not None:
            duration, sr, digest = decoded_cache[path]
            rates[str(sr)] += 1
            duration_sum += duration
            durations.append(duration)
            groups['pcm_hash'][digest].append(r)
    for field, code in [('path', 'duplicate_path'), ('pcm_hash', 'duplicate_content')]:
        for key, members in groups[field].items():
            if len(members) > 1:
                issues.append(dict(code=code, key=key, count=len(members),
                                   sample_ids=[r['sample_id'] for r in members[:5]],
                                   splits=sorted({r['split'] for r in members})))
    missing_sources = sum(not r['source_id'] for r in rows)
    if missing_sources:
        (issues if require_source_disjoint else warnings).append(dict(code='unknown_sources', count=missing_sources))
    if require_generator_disjoint and any(r['label'] and not r['generator'] for r in rows):
        issues.append(dict(code='unknown_generators'))
    source_overlaps = 0
    for field, strict in [('source_id', require_source_disjoint), ('speaker_id', False), ('generator', require_generator_disjoint)]:
        for key, members in groups[field].items():
            splits = {r['split'] for r in members} - {'unassigned'}
            if len(splits) > 1:
                if field == 'source_id':
                    source_overlaps += 1
                # Generator sharing in official train/dev is expected. Only
                # report as error for an explicitly generator-disjoint protocol.
                if field == 'generator' and not strict:
                    continue
                (issues if strict else warnings).append(dict(code=field.replace('_id', '') + '_overlap',
                                                             key=key, splits=sorted(splits)))
    return dict(ok=not issues, n_samples=len(rows), check_audio=check_audio,
                source_disjoint_status='overlap' if source_overlaps else 'unverified' if missing_sources else 'verified_metadata_only',
                audio_status='checked' if check_audio else 'not_checked',
                counts={field: dict(Counter(str(r[field]) for r in rows)) for field in ('label', 'dataset', 'split', 'generator', 'codec')},
                audio_summary=dict(readable_samples=len(durations), original_sample_rates=dict(rates), total_seconds=duration_sum,
                                   min_seconds=min(durations) if durations else None, max_seconds=max(durations) if durations else None),
                issues=issues, warnings=warnings,
                limitation='Exact decoded-PCM duplicates only; re-encoded/trimmed variants require trusted source mappings.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--require-source-disjoint', action='store_true')
    parser.add_argument('--require-generator-disjoint', action='store_true')
    args = parser.parse_args()
    _, roots = load_config(args.config)
    result = audit_manifest(read_manifest(args.manifest), roots, not args.metadata_only,
                            args.require_source_disjoint, args.require_generator_disjoint)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'ok': result['ok'], 'issues': len(result['issues']), 'warnings': len(result['warnings'])}))
    raise SystemExit(0 if result['ok'] else 1)

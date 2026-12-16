"""Reproducible custom source-disjoint, generator-disjoint split.

Official ASVspoof splits should normally be retained, not re-split by this tool.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from manifest import read_manifest, validate_rows, write_manifest


def generator_split(rows, train_generators, val_generators, test_generators, seed=42, ratios=(.7, .15, .15)):
    rows = validate_rows(rows)
    allowed = dict(zip(('train', 'val', 'test'), map(set, (train_generators, val_generators, test_generators))))
    if any(not x for x in allowed.values()) or any(allowed[a] & allowed[b] for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]):
        raise ValueError('generator sets must be nonempty and pairwise disjoint')
    observed = {r['generator'] for r in rows if r['label'] == 1}
    if not set.union(*allowed.values()) <= observed:
        raise ValueError('requested generator is not present')
    if any(not r['source_id'] for r in rows):
        raise ValueError('all samples require trusted source_id; no filename/random fallback')
    if any(r['label'] and not r['generator'] for r in rows):
        raise ValueError('spoof samples require generator metadata')
    if len(ratios) != 3 or any(x <= 0 for x in ratios) or abs(sum(ratios) - 1) > 1e-9:
        raise ValueError('three positive ratios must sum to one')
    sources = sorted({r['source_id'] for r in rows}, key=lambda x: (sha256(f'{seed}:{x}'.encode()).hexdigest(), x))
    nval, ntest = max(1, int(len(sources) * ratios[1])), max(1, int(len(sources) * ratios[2]))
    ntrain = len(sources) - nval - ntest
    if ntrain < 1:
        raise ValueError('not enough independent source groups for three splits')
    assignment = {source: ('train' if i < ntrain else 'val' if i < ntrain + nval else 'test') for i, source in enumerate(sources)}
    result = []
    for row in rows:
        split = assignment[row['source_id']]
        if row['label'] == 0 or row['generator'] in allowed[split]:
            result.append(dict(row, split=split))
    for split in allowed:
        if {r['label'] for r in result if r['split'] == split} != {0, 1}:
            raise ValueError(f'{split} lacks one class after filtering; change explicit groups/seed or add data')
    return sorted(result, key=lambda r: r['sample_id'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--protocol', required=True, help='JSON with train/val/test_generators, seed, ratios')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    protocol = json.loads(Path(args.protocol).read_text(encoding='utf-8'))
    rows = read_manifest(args.manifest)
    result = generator_split(rows, **protocol)
    write_manifest(result, args.output)
    metadata = dict(protocol=protocol, input_samples=len(rows), retained_samples=len(result),
                    excluded_samples=len(rows) - len(result),
                    input_sha256=sha256(Path(args.manifest).read_bytes()).hexdigest(),
                    output_sha256=sha256(Path(args.output).read_bytes()).hexdigest(),
                    policy='source groups first; generator filtering second; no per-file random split')
    Path(args.output + '.protocol.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False))

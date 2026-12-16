import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT.parent
B = UPSTREAM / 'B_to_C_LA384_L6_v1'
C = UPSTREAM / 'C_to_D_LA384'
RESULTS = ROOT / 'results'
MODEL = ROOT / 'models' / 'wav2vec2-base'
REVISION = '0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8'
FIELDS = ('experiment', 'dataset', 'condition', 'head', 'n_samples', 'n_bonafide',
          'n_spoof', 'eer', 'eer_percent', 'auc', 'eer_delta_pp', 'auc_delta', 'predictions')
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / 'A_data_evaluation')]
from metrics import compute_metrics


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def la384(split=None):
    rows = read_csv(B / 'real_manifest.csv')
    return [r for r in rows if split is None or r['split'] == split]


def audio_path(row):
    return B / 'audio_source/A_LA2019/LA' / row['path']


def summarize(rows, experiment, condition, head='mean_mlp', dataset='ASVspoof2019-LA384',
              predictions=None, baseline=None):
    if len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError(f'Duplicate IDs in {experiment}/{condition}/{head}')
    m = compute_metrics([int(r['label']) for r in rows], [float(r['score']) for r in rows])
    result = dict(experiment=experiment, dataset=dataset, condition=condition, head=head,
                  **{k: m[k] for k in FIELDS if k in m})
    if predictions is not None:
        result['predictions'] = Path(os.path.relpath(predictions, ROOT)).as_posix()
    if baseline is not None:
        result['eer_delta_pp'] = result['eer_percent'] - baseline['eer_percent']
        result['auc_delta'] = result['auc'] - baseline['auc']
    return result


SUMMARY_FILES = ('cross_generator', 'robustness', 'local_edit', 'cross_dataset_la', 'cross_dataset_df')


def combine():
    rows = []
    for name in SUMMARY_FILES:
        path = RESULTS / f'{name}_summary.csv'
        if path.exists():
            rows.extend(read_csv(path))
    write_csv(ROOT / 'generalization_results.csv', rows, FIELDS)


if __name__ == '__main__':
    combine()

"""Binary detection metrics; label=1 and larger score mean spoof.

EER is linearly interpolated at the FPR/FNR crossing using distinct score
thresholds (ties processed together). It is NOT the official discrete EER
approximation. For challenge tables use the official evaluation package.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from manifest import read_manifest


def compute_metrics(labels, scores, probabilities=None, bins=10):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores) or not len(labels):
        raise ValueError('labels/scores must be nonempty one-dimensional arrays of equal length')
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError('labels must be 0/1 and scores must be finite')
    npos, nneg = int(np.sum(labels == 1)), int(np.sum(labels == 0))
    if not npos or not nneg:
        raise ValueError('EER and AUC require both classes')
    order = np.argsort(-scores, kind='stable')
    sorted_scores, sorted_labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(scores) - 1]
    tpr = np.r_[0., np.cumsum(sorted_labels)[ends] / npos]
    fpr = np.r_[0., np.cumsum(1 - sorted_labels)[ends] / nneg]
    delta = fpr - (1 - tpr)
    index = int(np.flatnonzero(delta >= 0)[0])
    if delta[index] == 0:
        eer = float(fpr[index])
    else:
        fraction = -delta[index - 1] / (delta[index] - delta[index - 1])
        eer = float(fpr[index - 1] + fraction * (fpr[index] - fpr[index - 1]))
    result = dict(n_samples=len(labels), n_bonafide=nneg, n_spoof=npos, eer=eer, eer_percent=100 * eer,
                  auc=float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)),
                  eer_method='distinct-score ROC, linear FPR/FNR crossing')
    if probabilities is not None:
        p = np.asarray(probabilities, dtype=float)
        if p.shape != labels.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError('probabilities must be finite P(spoof) in [0,1], one per sample')
        if not isinstance(bins, int) or bins <= 0:
            raise ValueError('bins must be a positive integer')
        assignment = np.minimum((p * bins).astype(int), bins - 1)
        ece = 0.
        for b in range(bins):
            members = assignment == b
            if members.any():
                ece += float(members.mean() * abs(p[members].mean() - labels[members].mean()))
        result.update(brier=float(np.mean((p - labels) ** 2)), ece=ece, ece_bins=bins,
                      ece_definition='equal-width P(spoof) bins; abs(mean probability - spoof frequency); empty bins ignored')
    return result


def evaluate_predictions(rows, predictions, score_direction='spoof'):
    """Join by ID; grouped generator scores include matched-domain bonafide pool.

    probability (optional) must always be P(spoof), independent of score_direction.
    rows should already be filtered to the intended evaluation split/subset.
    """
    if score_direction not in {'spoof', 'bonafide'}:
        raise ValueError('score_direction must be spoof or bonafide')
    ids = [r['sample_id'] for r in rows]
    predicted_ids = [r['sample_id'] for r in predictions]
    if not ids or len(ids) != len(set(ids)) or len(predicted_ids) != len(set(predicted_ids)):
        raise ValueError('empty evaluation or duplicate sample_id')
    if set(ids) != set(predicted_ids):
        raise ValueError(f'prediction coverage mismatch: missing={len(set(ids)-set(predicted_ids))}, extra={len(set(predicted_ids)-set(ids))}')
    by_id = {p['sample_id']: p for p in predictions}
    labels = np.asarray([r['label'] for r in rows])
    scores = np.asarray([float(by_id[x]['score']) for x in ids])
    if score_direction == 'bonafide':
        scores = -scores
    has_probability = [by_id[x].get('probability') not in (None, '') for x in ids]
    if any(has_probability) and not all(has_probability):
        raise ValueError('probability must be supplied for every prediction or none')
    probabilities = np.asarray([float(by_id[x]['probability']) for x in ids]) if all(has_probability) else None
    # Validate once, before any small group can conceal bad input as single_class.
    overall = compute_metrics(labels, scores, probabilities)

    def summarize(indices):
        y = labels[indices]
        if len(set(y.tolist())) < 2:
            return dict(status='single_class', n_samples=len(y), n_bonafide=int(np.sum(y == 0)),
                        n_spoof=int(np.sum(y == 1)), eer=None, eer_percent=None, auc=None)
        return dict(status='ok', **compute_metrics(y, scores[indices], None if probabilities is None else probabilities[indices]))

    domains = sorted({(r['dataset'], r['track'], r['split']) for r in rows})
    result = dict(score_direction='higher_is_spoof', input_score_direction=score_direction,
                  probability_direction='P(spoof)', overall=overall, by_dataset={}, by_generator={}, by_codec={})
    for domain in domains:
        selected = [i for i, r in enumerate(rows) if (r['dataset'], r['track'], r['split']) == domain]
        key = '/'.join(domain)
        result['by_dataset'][key] = summarize(selected)
        for generator in sorted({rows[i]['generator'] for i in selected if labels[i] == 1}):
            indices = [i for i in selected if labels[i] == 0 or rows[i]['generator'] == generator]
            result['by_generator'][key + '/' + (generator or 'unknown')] = summarize(indices)
        for codec in sorted({rows[i]['codec'] for i in selected}):
            result['by_codec'][key + '/' + (codec or 'unknown')] = summarize([i for i in selected if rows[i]['codec'] == codec])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--predictions', required=True, help='CSV: sample_id,score[,probability]')
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    parser.add_argument('--score-direction', choices=['spoof', 'bonafide'], default='spoof')
    args = parser.parse_args()
    rows = [r for r in read_manifest(args.manifest) if r['split'] == args.split]
    with Path(args.predictions).open(encoding='utf-8-sig', newline='') as f:
        result = evaluate_predictions(rows, list(csv.DictReader(f)), args.score_direction)
    result.update(manifest=args.manifest, predictions=args.predictions, evaluated_split=args.split)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result['overall'], ensure_ascii=False))

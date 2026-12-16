from common import C, FIELDS, RESULTS, la384, read_csv, summarize, write_csv, write_json


def main():
    train, val, test = (la384(split) for split in ('train', 'val', 'test'))
    seen = {r['attack_id'] for r in train if r['label'] == '1'}
    dev = {r['attack_id'] for r in val if r['label'] == '1'}
    unseen = {r['attack_id'] for r in test if r['label'] == '1'}
    by_split = [set(r['source_id'] for r in rows if r['source_id']) for rows in (train, val, test)]
    overlap = (by_split[0] | by_split[1]) & by_split[2]
    if (seen | dev) & unseen or overlap:
        raise ValueError('Test generator/source overlap with train/dev')
    pred_dir = C / 'results/evaluation'
    scores = read_csv(pred_dir / 'test_predictions.csv')
    by_id = {r['sample_id']: r for r in scores}
    if len(by_id) != len(scores) or set(by_id) != {r['sample_id'] for r in test}:
        raise ValueError('C predictions must cover the LA384 test set exactly')
    for row in test:
        if row['label'] != by_id[row['sample_id']]['label']:
            raise ValueError(f'Label mismatch: {row["sample_id"]}')
    rows = [{**r, 'score': by_id[r['sample_id']]['score']} for r in test]
    path = RESULTS / 'cross_generator_predictions.csv'
    write_csv(path, rows)
    results = [summarize(rows, 'cross_generator', 'unseen_all', predictions=path)]
    real = [r for r in rows if r['label'] == '0']
    for attack in sorted(unseen):
        subset = real + [r for r in rows if r['attack_id'] == attack and r['label'] == '1']
        results.append(summarize(subset, 'cross_generator', attack, predictions=path))
    dev_path = pred_dir / 'val_predictions.csv'
    dev_scores = read_csv(dev_path)
    if {r['sample_id']: r['label'] for r in dev_scores} != {r['sample_id']: r['label'] for r in val}:
        raise ValueError('C validation predictions do not match B manifest')
    results.append(summarize(dev_scores, 'cross_generator', 'seen_dev_reference', predictions=dev_path))
    write_csv(RESULTS / 'cross_generator_summary.csv', results, FIELDS)
    write_json(RESULTS / 'cross_generator_audit.json', {'train_attacks': sorted(seen),
        'dev_attacks': sorted(dev), 'test_attacks': sorted(unseen), 'shared_source_ids': sorted(overlap),
        'source_id_missing': sum(not r['source_id'] for r in train + val + test),
        'test_source_ids': len(by_split[2]), 'bonafide_pool_reused': len(real),
        'dev_reference': 'Used to select the head. Dev and eval have different samples and speakers.'})
    print(f'Cross-generator: {len(rows)} eval rows and {len(unseen)} held-out attacks', flush=True)


if __name__ == '__main__':
    main()

import argparse
from concurrent.futures import ThreadPoolExecutor

from augmentation import CONDITIONS, transform
from common import C, FIELDS, RESULTS, audio_path, la384, read_csv, summarize, write_csv, write_json
from inference import Inference, read_audio, verify_live


def main():
    parser = argparse.ArgumentParser(description='Paired test of compression and signal conditions')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    encoder = Inference(device=args.device, threads=args.threads)
    verify_live(encoder)
    rows = la384('test')
    waveforms = [read_audio(audio_path(row)) for row in rows]
    original = {r['sample_id']: float(r['score'])
                for r in read_csv(C / 'results/evaluation/test_predictions.csv')}
    summaries = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for condition in CONDITIONS:
            path = RESULTS / 'robustness' / f'{condition}.csv'
            jobs = [pool.submit(transform, x, condition, r['sample_id']) for x, r in zip(waveforms, rows)]
            scores = []
            for row, clean, job in zip(rows, waveforms, jobs):
                audio, decoded_len = job.result()
                pred = encoder.score(encoder.features(audio))['mean_mlp']
                scores.append({**row, **pred, 'condition': condition, 'clean_samples': len(clean),
                               'decoded_samples': decoded_len, 'input_samples': len(audio)})
            if condition == 'clean':
                error = max(abs(r['score'] - original[r['sample_id']]) for r in scores)
                if error > 0.001:
                    raise ValueError(f'Full clean score parity failed: {error}')
                write_json(RESULTS / 'robustness_clean_check.json', {'samples': len(scores),
                                                                     'max_score_abs_diff': error})
            write_csv(path, scores)
            result = summarize(scores, 'robustness', condition, predictions=path,
                               baseline=summaries[0] if summaries else None)
            summaries.append(result)
            write_csv(RESULTS / 'robustness_summary.csv', summaries, FIELDS)
            print(f"{condition}: EER {result['eer_percent']:.2f}%, AUC {result['auc']:.4f}", flush=True)


if __name__ == '__main__':
    main()

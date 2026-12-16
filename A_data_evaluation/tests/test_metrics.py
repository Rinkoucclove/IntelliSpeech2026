import importlib

import numpy as np
import pytest


def api():
    assert importlib.util.find_spec('metrics'), 'metrics 尚未实现'
    return importlib.import_module('metrics')


@pytest.mark.parametrize('y,s,auc,eer', [
    ([0, 0, 1, 1], [.1, .2, .8, .9], 1., 0.),
    ([0, 0, 1, 1], [.9, .8, .2, .1], 0., 1.),
    ([0, 0, 1, 1], [.5, .5, .5, .5], .5, .5),
    ([0, 0, 1, 1], [.1, .4, .35, .8], .75, .5),
    ([0, 1], [0., 0.], .5, .5),
])
def test_hand_checked_roc_cases(y, s, auc, eer):
    result = api().compute_metrics(y, s)
    assert result['auc'] == pytest.approx(auc)
    assert result['eer'] == pytest.approx(eer)
    assert result['eer_percent'] == pytest.approx(eer * 100)


def test_tie_order_invariance():
    m = api()
    assert m.compute_metrics([0, 1, 0, 1], [1, 1, 2, 2])['eer'] == m.compute_metrics([1, 0, 1, 0], [1, 1, 2, 2])['eer']


@pytest.mark.parametrize('y,s', [([0, 0], [1, 2]), ([], []), ([0, 1], [1]), ([0, 2], [1, 2]), ([0, 1], [0, np.nan]), ([0, 1], [0, np.inf])])
def test_invalid_metric_inputs(y, s):
    with pytest.raises(ValueError):
        api().compute_metrics(y, s)


def test_calibration_independent_probability_field():
    m = api()
    r = m.compute_metrics([0, 1], [-3, 3], probabilities=[.1, .9])
    assert r['brier'] == pytest.approx(.01)
    assert r['ece'] == pytest.approx(.1)
    r = m.compute_metrics([0, 1], [0, 1], probabilities=[0, 1])
    assert r['ece'] == r['brier'] == 0
    with pytest.raises(ValueError):
        m.compute_metrics([0, 1], [-3, 3], probabilities=[-3, 3])
    with pytest.raises(ValueError):
        m.compute_metrics([0, 1], [-3, 3], probabilities=[.1, .9], bins=0)


def eval_rows():
    return [dict(sample_id=str(i), label=label, dataset='d', track='LA', split='test', generator=gen, codec='raw')
            for i, (label, gen) in enumerate([(0, 'bonafide'), (1, 'g1'), (1, 'g2')])]


def test_prediction_id_join_generator_control_and_direction():
    rows = eval_rows()
    p = [{'sample_id': '2', 'score': .9}, {'sample_id': '0', 'score': .1}, {'sample_id': '1', 'score': .8}]
    r = api().evaluate_predictions(rows, p)
    assert r['overall']['auc'] == 1
    assert r['by_generator']['d/LA/test/g1']['n_bonafide'] == 1
    assert r['by_generator']['d/LA/test/g1']['auc'] == 1
    p = [dict(x, score=-x['score']) for x in p]
    assert api().evaluate_predictions(rows, p, score_direction='bonafide')['overall']['auc'] == 1
    rows[0]['codec'] = 'other'
    r = api().evaluate_predictions(rows, p)
    assert r['by_codec']['d/LA/test/raw']['status'] == 'single_class'


@pytest.mark.parametrize('preds', [
    [{'sample_id': '0', 'score': .1}],
    [{'sample_id': str(i), 'score': .5} for i in range(4)],
    [{'sample_id': '0', 'score': .1}] * 3,
])
def test_prediction_coverage_mismatch_rejected(preds):
    with pytest.raises(ValueError):
        api().evaluate_predictions(eval_rows(), preds)


def test_direct_api_does_not_truncate_invalid_labels():
    rows = eval_rows()[:2]
    rows[0]['label'], rows[1]['label'] = .9, 1.9
    with pytest.raises(ValueError):
        api().evaluate_predictions(rows, [dict(sample_id='0', score=0), dict(sample_id='1', score=1)])


def test_finite_extreme_scores_do_not_overflow_when_detecting_ties():
    with np.errstate(over='raise'):
        assert api().compute_metrics([0, 1], [-1e308, 1e308])['auc'] == 1

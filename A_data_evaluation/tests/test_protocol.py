import importlib

import numpy as np
import pytest
import soundfile as sf


def api(name):
    assert importlib.util.find_spec(name), f'{name} 尚未实现'
    return importlib.import_module(name)


def grouped_rows():
    return [{'sample_id': f'{i}:{g}', 'utterance_id': f'{i}:{g}', 'root_key': 'x', 'path': f'{i}:{g}.wav',
             'label': int(g != 'bonafide'), 'dataset': 'wavefake', 'track': 'wavefake', 'split': 'unassigned',
             'source_id': f'lj:{i}', 'generator': g, 'speaker_id': 'single'}
            for i in range(30) for g in ['bonafide', 'g1', 'g2', 'g3']]


def test_source_and_generator_isolation_is_repeatable():
    s = api('split_protocol')
    rows = grouped_rows()
    out = s.generator_split(rows, ['g1'], ['g2'], ['g3'])
    assert out == s.generator_split(list(reversed(rows)), ['g1'], ['g2'], ['g3'])
    assert {r['split'] for r in out} == {'train', 'val', 'test'}
    sources = [{r['source_id'] for r in out if r['split'] == x} for x in ['train', 'val', 'test']]
    assert not sources[0] & sources[1] and not sources[1] & sources[2] and not sources[0] & sources[2]
    assert {r['generator'] for r in out if r['split'] == 'test' and r['label']} == {'g3'}
    for split in ['train', 'val', 'test']:
        assert {r['label'] for r in out if r['split'] == split} == {0, 1}


def test_invalid_grouping_never_falls_back_to_random():
    s = api('split_protocol')
    rows = grouped_rows()
    with pytest.raises(ValueError):
        s.generator_split(rows, ['g1'], ['g1'], ['g3'])
    rows[0]['source_id'] = ''
    with pytest.raises(ValueError, match='source_id'):
        s.generator_split(rows, ['g1'], ['g2'], ['g3'])
    with pytest.raises(ValueError):
        s.generator_split(grouped_rows(), ['g1'], ['g2'], ['missing'])
    with pytest.raises(ValueError):
        s.generator_split(grouped_rows()[:4], ['g1'], ['g2'], ['g3'])


def test_audit_missing_corrupt_duplicate_and_source_overlap(tmp_path):
    a = api('audit')
    sf.write(tmp_path / 'good.wav', np.ones(100) * .1, 16000)
    (tmp_path / 'bad.wav').write_text('not audio')
    rows = grouped_rows()[:4]
    for r, path, split in zip(rows, ['good.wav', 'good.wav', 'bad.wav', 'missing.wav'], ['train', 'test', 'test', 'test']):
        r['path'], r['split'] = path, split
    result = a.audit_manifest(rows, {'x': tmp_path}, require_source_disjoint=True)
    codes = {x['code'] for x in result['issues']}
    assert {'missing_file', 'unreadable_audio', 'duplicate_path', 'source_overlap'} <= codes
    assert result['ok'] is False
    assert result['n_samples'] == 4


def test_audit_hash_duplicate_with_different_paths(tmp_path):
    a = api('audit')
    sf.write(tmp_path / 'one.wav', np.arange(100) / 1000, 16000)
    (tmp_path / 'two.wav').write_bytes((tmp_path / 'one.wav').read_bytes())
    rows = grouped_rows()[:2]
    rows[0].update(path='one.wav', split='train', source_id='lj:1')
    rows[1].update(path='two.wav', split='test', source_id='lj:2')
    out = a.audit_manifest(rows, {'x': tmp_path})
    assert 'duplicate_content' in {i['code'] for i in out['issues']}


def test_official_overlap_warned_and_unknown_sources_not_verified(tmp_path):
    a = api('audit')
    rows = grouped_rows()[:2]
    rows[0].update(split='train', source_id='')
    rows[1].update(split='val', source_id='')
    out = a.audit_manifest(rows, {'x': tmp_path}, check_audio=False)
    assert out['source_disjoint_status'] == 'unverified'
    assert 'speaker_overlap' in {w['code'] for w in out['warnings']}
    assert out['ok'] is True

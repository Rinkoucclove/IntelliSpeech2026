import csv
import importlib
import json
from pathlib import Path

import pytest


def api():
    assert importlib.util.find_spec('manifest'), '统一索引模块尚未实现'
    return importlib.import_module('manifest')


def asv_config(tmp_path, kind='asvspoof2019', track='LA', text=None):
    (tmp_path / 'keys.txt').write_text(text or 'LA_01 LA_T_01 - A01 spoof\nLA_02 LA_T_02 - - bonafide\n')
    return {'roots': {'audio': str(tmp_path)}, 'sources': [
        {'type': kind, 'root_key': 'audio', 'protocol': 'keys.txt',
         'audio_dir': 'flac', 'track': track, 'partition': 'train'}]}


def test_2019_mapping_roundtrip_portable_paths(tmp_path):
    m = api()
    rows = m.build_manifest(asv_config(tmp_path), tmp_path)
    assert [r['label'] for r in rows] == [1, 0]
    assert rows[0]['split'] == 'train'
    assert rows[0]['attack_id'] == 'A01'
    assert rows[0]['source_id'] == ''  # no false claim based on filename
    assert rows[0]['path'] == 'flac/LA_T_01.flac'
    assert rows[0]['sample_id'] == 'asvspoof2019:LA:LA_T_01'
    m.write_manifest(rows, tmp_path / 'manifest.csv')
    assert m.read_manifest(tmp_path / 'manifest.csv') == rows
    assert m.resolve_audio(rows[0], {'audio': tmp_path}) == tmp_path / 'flac/LA_T_01.flac'


@pytest.mark.parametrize('track,text', [
    ('LA', 'LA_0009 LA_E_9332881 alaw ita_tx A07 spoof notrim eval\nLA_1 LA_E_2 none loc_tx - bonafide notrim progress\n'),
    ('DF', 'LA_0023 DF_E_2000011 nocodec asvspoof A14 spoof notrim eval traditional_vocoder - - - -\nLA_1 DF_E_2 nocodec asvspoof - bonafide notrim hidden bonafide - - - -\n'),
])
def test_2021_full_keys_default_eval_only(tmp_path, track, text):
    m = api()
    config = asv_config(tmp_path, 'asvspoof2021', track, text)
    rows = m.build_manifest(config, tmp_path)
    assert len(rows) == 1
    assert rows[0]['split'] == 'test'
    assert rows[0]['subset'] == 'eval'
    assert rows[0]['codec'] in {'alaw', 'nocodec'}
    assert rows[0]['protocol_raw'] == text.splitlines()[0]
    config['sources'][0]['subsets'] = ['eval', 'progress', 'hidden']
    assert len(m.build_manifest(config, tmp_path)) == 2


@pytest.mark.parametrize('line', ['LA_1 U1 - A01 unknown', 'LA_1 U1 spoof', 'LA_1 U1 - A01 spoof extra'])
def test_bad_official_rows_rejected(tmp_path, line):
    m = api()
    with pytest.raises(ValueError):
        m.build_manifest(asv_config(tmp_path, text=line), tmp_path)


def test_duplicate_id_and_invalid_label_rejected(tmp_path):
    m = api()
    rows = m.build_manifest(asv_config(tmp_path), tmp_path)
    with pytest.raises(ValueError, match='duplicate'):
        m.write_manifest(rows + rows, tmp_path / 'bad.csv')
    rows[0]['label'] = 2
    with pytest.raises(ValueError, match='label'):
        m.write_manifest(rows, tmp_path / 'bad.csv')


def test_source_map_and_wavefake_pairs(tmp_path):
    m = api()
    (tmp_path / 'real').mkdir()
    (tmp_path / 'melgan').mkdir()
    (tmp_path / 'real/LJ001-0001.wav').touch()
    (tmp_path / 'melgan/LJ001-0001_gen.wav').touch()
    config = {'roots': {'wf': str(tmp_path)}, 'sources': [{
        'type': 'wavefake', 'root_key': 'wf', 'directories': [
            {'name': 'real', 'audio_dir': 'real', 'label': 'bonafide', 'source_corpus': 'ljspeech', 'source_pattern': r'(LJ\d+-\d+)'},
            {'name': 'melgan', 'audio_dir': 'melgan', 'label': 'spoof', 'generator': 'melgan', 'source_corpus': 'ljspeech', 'source_pattern': r'(LJ\d+-\d+)_gen'},
        ]}]}
    rows = m.build_manifest(config, tmp_path)
    assert len(rows) == 2
    assert {r['source_id'] for r in rows} == {'ljspeech:LJ001-0001'}
    assert {r['label'] for r in rows} == {0, 1}
    assert {r['split'] for r in rows} == {'unassigned'}
    config['sources'][0]['directories'] = config['sources'][0]['directories'][1:]
    with pytest.raises(ValueError, match='bonafide'):
        m.build_manifest(config, tmp_path)
    config = asv_config(tmp_path)
    (tmp_path / 'mapping.csv').write_text('utterance_id,source_id\nLA_T_01,vctk:p001_001\n')
    config['sources'][0]['source_map'] = 'mapping.csv'
    assert m.build_manifest(config, tmp_path)[0]['source_id'] == 'vctk:p001_001'


def test_wavefake_unknown_filename_rule_fails(tmp_path):
    m = api()
    (tmp_path / 'x').mkdir()
    (tmp_path / 'x/unexpected.wav').touch()
    config = {'roots': {'wf': str(tmp_path)}, 'sources': [{'type': 'wavefake', 'root_key': 'wf', 'directories': [
        {'name': 'real', 'audio_dir': 'x', 'label': 'bonafide', 'source_corpus': 'lj', 'source_pattern': '(LJ[0-9]+)'}]}]}
    with pytest.raises(ValueError, match='pattern'):
        m.build_manifest(config, tmp_path)


def test_explicit_source_map_overrides_filename_guess(tmp_path):
    m = api()
    for folder in ['real', 'fake']:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / 'LJ001-0001.wav').touch()
    (tmp_path / 'source.csv').write_text('utterance_id,source_id\nLJ001-0001,trusted:original_002\n')
    entries = [dict(name=folder, audio_dir=folder, label=key, generator='g1', source_corpus='ljspeech',
                    source_pattern=r'(LJ\d+-\d+)', source_map='source.csv')
               for folder, key in [('real', 'bonafide'), ('fake', 'spoof')]]
    config = dict(roots={'wf': str(tmp_path)}, sources=[dict(type='wavefake', root_key='wf', directories=entries)])
    assert {r['source_id'] for r in m.build_manifest(config, tmp_path)} == {'trusted:original_002'}


@pytest.mark.parametrize('kind,track,line', [
    ('asvspoof2019', 'LA', 'LA_1 U1 A01 - spoof'),
    ('asvspoof2019', 'LA', 'LA_1 U1 - - spoof'),
    ('asvspoof2021', 'LA', 'LA_1 U1 ita_tx alaw A07 spoof notrim eval'),
    ('asvspoof2021', 'LA', 'LA_1 U1 alaw ita_tx A07 spoof eval notrim'),
    ('asvspoof2021', 'DF', 'LA_1 U1 asvspoof nocodec A07 spoof notrim eval traditional_vocoder - - - -'),
])
def test_protocol_column_semantics_rejected(tmp_path, kind, track, line):
    with pytest.raises(ValueError):
        api().build_manifest(asv_config(tmp_path, kind, track, line), tmp_path)


def test_real_official_2021_la_values_not_in_readme_examples(tmp_path):
    text = ('LA_0009 LA_E_5656373 alaw ita_tx bonafide bonafide notrim eval\n'
            'LA_0009 LA_E_1736545 none - A07 spoof notrim eval\n'
            'LA_0009 LA_E_2825016 alaw loc_tx A09 spoof only_speech hidden\n')
    config = asv_config(tmp_path, 'asvspoof2021', 'LA', text)
    config['sources'][0]['subsets'] = ['eval', 'hidden']
    rows = api().build_manifest(config, tmp_path)
    assert [r['label'] for r in rows] == [0, 1, 1]
    assert rows[1]['transmission'] == '-'
    assert rows[2]['trim'] == 'only_speech'


def test_real_official_df_non_asvspoof_generator_is_preserved(tmp_path):
    text = 'TEF2 DF_E_2000013 low_m4a vcc2020 Task1-team20 spoof notrim eval neural_vocoder_nonautoregressive Task1 team20 FF E\n'
    rows = api().build_manifest(asv_config(tmp_path, 'asvspoof2021', 'DF', text), tmp_path)
    assert rows[0]['attack_id'] == 'Task1-team20'
    assert rows[0]['generator'] == 'vcc2020:Task1-team20'
    assert rows[0]['source_corpus'] == 'vcc2020'

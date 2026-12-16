import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


def test_demo_end_to_end_with_three_format_adapters(tmp_path):
    assert importlib.util.find_spec('demo'), '端到端示例尚未实现'
    result = subprocess.run([sys.executable, 'demo.py', '--output-dir', str(tmp_path / 'demo')], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / 'demo/report.json').read_text())
    assert report['synthetic_only'] is True
    assert set(report['adapters']) == {'asvspoof2019', 'asvspoof2021_LA', 'asvspoof2021_DF', 'wavefake'}
    assert report['batch_shape'][0] == 4
    assert report['audit']['ok'] is True
    assert report['custom_split_audit']['ok'] is True
    assert report['metrics']['overall']['auc'] == 1
    assert report['metrics']['overall']['brier'] > 0
    assert report['formal_datasets_verified'] is False
    config = tmp_path / 'demo/config.json'
    manifest = tmp_path / 'demo/data_manifest.csv'
    predictions = tmp_path / 'demo/predictions.csv'
    for command in [
        ['manifest.py', '--config', str(config), '--output', str(tmp_path / 'rebuilt.csv')],
        ['audit.py', '--manifest', str(manifest), '--config', str(config), '--output', str(tmp_path / 'audit.json')],
        ['metrics.py', '--manifest', str(manifest), '--predictions', str(predictions), '--output', str(tmp_path / 'metrics.json')],
        ['split_protocol.py', '--manifest', str(tmp_path / 'demo/wavefake.csv'), '--protocol', str(tmp_path / 'demo/split.json'), '--output', str(tmp_path / 'split.csv')],
    ]:
        done = subprocess.run([sys.executable] + command, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
    assert (tmp_path / 'rebuilt.csv').read_bytes() == manifest.read_bytes()
    assert json.loads((tmp_path / 'split.csv.protocol.json').read_text())['excluded_samples'] > 0

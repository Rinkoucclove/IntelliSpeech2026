"""Run from the extracted A_LA2019 folder with Python 3.10+."""
from pathlib import Path
from hashlib import sha256
import json
import soundfile as sf
from torch.utils.data import DataLoader
from manifest import load_config, read_manifest, build_manifest, resolve_audio
from dataset import AudioDataset, collate_audio
from audit import audit_manifest

if not __debug__:
    raise SystemExit("Run without -O")
for line in Path("SHA256SUMS").read_text().splitlines():
    digest, name = line.split("  ", 1)
    assert sha256(Path(name).read_bytes()).hexdigest() == digest, name
config, roots = load_config("configs/local.json")
rows = read_manifest("real_manifest.csv")
assert rows == build_manifest(config, Path("configs"))
assert len(rows) == len(list(Path("LA").rglob("*.flac"))) == 384
result = audit_manifest(rows, roots, require_source_disjoint=True)
assert result["ok"] and not result["warnings"]
saved = json.loads(Path("real_audit.json").read_text())
assert all(result[k] == saved[k] for k in ("n_samples","counts","source_disjoint_status","issues","warnings"))
for split, subset, n, genuine in [("train","train",192,13),("val","dev",96,7),("test","eval",96,18)]:
    ds = AudioDataset(rows, roots, split=split)
    assert len(ds) == n and sum(r["label"] == 0 for r in ds.rows) == genuine
    seen = []
    for batch in DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_audio):
        for i, r in enumerate(batch["metadata"]):
            info = sf.info(resolve_audio(r, roots))
            assert r["subset"] == subset and r["data_kind"] == "official_subset"
            assert r["label"] == int(batch["label"][i]) == {"bonafide":0,"spoof":1}[r["protocol_raw"].split()[-1]]
            assert info.samplerate == 16000 and info.channels == 1
            assert info.frames == int(batch["lengths"][i]) == int(batch["attention_mask"][i].sum())
            assert not batch["waveform"][i,info.frames:].any()
            seen.append(r["sample_id"])
    assert seen == [r["sample_id"] for r in ds.rows]
    print(split, len(seen), "OK")
print("PASS: checksums, manifest, audit and DataLoader")

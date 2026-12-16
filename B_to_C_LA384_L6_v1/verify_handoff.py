"""Verify package hashes, both models/all splits, and a trainable head's backward pass."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader
from c_cached_dataset import CachedLA384Dataset, collate_cached, masked_mean


def main():
    root = Path(__file__).resolve().parent
    torch.set_num_threads(4)
    checked = 0
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        assert path.is_relative_to(root)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, relative
        checked += 1
    with (root / "real_manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        original = list(csv.DictReader(stream))
    counts = {}
    for model in ("wavlm", "wav2vec2"):
        counts[model] = {}
        for split, expected in (("train", 192), ("val", 96), ("test", 96)):
            ds = CachedLA384Dataset(model, split, root)
            assert len(ds) == expected
            reference = [row for row in original if row["split"] == split]
            seen, labels = [], []
            for batch in DataLoader(ds, batch_size=8, collate_fn=collate_cached):
                x, mask = batch["features"], batch["frame_mask"]
                assert mask.dtype == torch.bool and torch.isfinite(x).all()
                assert torch.count_nonzero(x[~mask]) == 0
                assert not torch.is_inference(x) and not x.requires_grad
                seen.extend(batch["sample_ids"])
                labels.extend(batch["label"].tolist())
            assert seen == [row["sample_id"] for row in reference]
            assert labels == [int(row["label"]) for row in reference]
            counts[model][split] = len(seen)
        batch = next(iter(DataLoader(CachedLA384Dataset(model, "train", root),
                                    batch_size=8, collate_fn=collate_cached)))
        pooled = masked_mean(batch["features"], batch["frame_mask"])
        head = torch.nn.Linear(768, 2)
        logits = head(pooled)
        torch.nn.functional.cross_entropy(logits, batch["label"]).backward()
        assert torch.isfinite(head.weight.grad).all()
    assert "transformers" not in sys.modules and "huggingface_hub" not in sys.modules
    report = {"status": "PASS", "sha256_files_verified": checked, "split_counts": counts,
              "portable_relative_paths": True, "encoders_or_hf_imported": False,
              "linear_backward_pass": True, "trained_classifier": False,
              "tested_torch": str(torch.__version__), "tested_python": sys.version.split()[0]}
    (root / "C_portability_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

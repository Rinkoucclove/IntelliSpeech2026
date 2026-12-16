"""LA384-v1 manifest -> per-ID frozen feature cache -> batches for member C.

Default is cache-only: a missing/stale entry cannot silently run an encoder.
Source FLACs must remain available for content fingerprint checks.
"""
import csv
import json
from pathlib import Path

import torch
from feature_cache import FeatureCache

PROJECT = Path(__file__).resolve().parent
DATA_DIR = PROJECT / "data/LA384-v1/A_LA2019"
CACHE_DIR = PROJECT / "feature_cache_LA384_v1"
PREPROCESSING_VERSION = FeatureCache.PREPROCESSING_VERSION + "|LA384-v1;full-length;no-crop"


def cache_miss(*args, **kwargs):
    raise RuntimeError("LA384 cache missing/stale: run build_la384_cache.py first")


class LA384Features:
    def __init__(self, model="wavlm", layer=6, data_dir=DATA_DIR, cache_dir=CACHE_DIR,
                 cache_only=True, extractor_factory=None):
        self.data_dir = Path(data_dir).resolve()
        config_path = self.data_dir / "configs/local.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        roots = {key: (config_path.parent / path).resolve() for key, path in config["roots"].items()}
        self.manifest_path = self.data_dir / "real_manifest.csv"
        with self.manifest_path.open(encoding="utf-8-sig", newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        if len(self.rows) != 384:
            raise ValueError("Expected the versioned LA384-v1 manifest with 384 rows")
        self.by_id, self.paths = {}, {}
        for row in self.rows:
            sid = row["sample_id"]
            if (not sid or sid in self.by_id or row["data_kind"] != "official_subset"
                    or row["label"] not in ("0", "1") or row["split"] not in ("train", "val", "test")):
                raise ValueError(f"Invalid LA384 manifest record: {sid}")
            root = roots[row["root_key"]]
            path = (root / row["path"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"Missing/out-of-root audio path: {path}")
            row["label"] = int(row["label"])
            self.by_id[sid], self.paths[sid] = row, path
        kwargs = {"preprocessing_version": PREPROCESSING_VERSION}
        if cache_only:
            kwargs["extractor_factory"] = cache_miss
        elif extractor_factory is not None:
            kwargs["extractor_factory"] = extractor_factory
        self.cache = FeatureCache(cache_dir, model=model, layer=layer, **kwargs)

    def ids(self, split):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        return [row["sample_id"] for row in self.rows if row["split"] == split]

    def batch(self, sample_ids):
        ids = list(sample_ids)
        # Resolve labels by ID, never by a CSV row position or DataLoader order.
        metadata = [dict(self.by_id[sid]) for sid in ids]
        batch = self.cache.read_batch(ids)
        batch["label"] = torch.tensor([row["label"] for row in metadata], dtype=torch.long)
        batch["metadata"] = metadata
        return batch

    def iter_batches(self, split, batch_size=8):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        ids = self.ids(split)
        for start in range(0, len(ids), batch_size):
            yield self.batch(ids[start:start + batch_size])

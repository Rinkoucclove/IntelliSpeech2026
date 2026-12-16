"""Build and verify both layer-6 LA384 caches, without classifier training."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
from feature_cache import file_sha256
from speech_features import SpeechFeatures
from la384_features import LA384Features, DATA_DIR, CACHE_DIR, PREPROCESSING_VERSION


class CountedFeatures(SpeechFeatures):
    forwards = 0

    def forward_one(self, path):
        type(self).forwards += 1
        return super().forward_one(path)


def tensor_sha(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def forbidden(*args, **kwargs):
    raise AssertionError("Cache-only verification attempted encoder execution")


def write_json(path, report):
    Path(path).write_text(json.dumps(report, indent=2, ensure_ascii=False,
        default=lambda value: sorted(value) if isinstance(value, set) else str(value)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("both", "wavlm", "wav2vec2"), default="both")
    parser.add_argument("--layer", type=int, choices=(1, 6, 12), default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--report", type=Path, default=Path("la384_cache_results.json"))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    models = ("wavlm", "wav2vec2") if args.model == "both" else (args.model,)
    result = {"dataset": "LA384-v1", "source": "official_subset", "status": "RUNNING",
              "layer": args.layer, "device": "cpu", "threads": args.threads,
              "preprocessing_version": PREPROCESSING_VERSION, "models": {},
              "scope": "Frozen feature extraction and cache handoff; no classifier training or EER/AUC"}
    for model in models:
        start = time.perf_counter()
        CountedFeatures.forwards = 0
        ds = LA384Features(model, args.layer, args.data_dir, args.cache_dir,
                           cache_only=False, extractor_factory=CountedFeatures)
        checksums, records, lengths = {}, [], {}
        for i, row in enumerate(ds.rows, 1):
            sid = row["sample_id"]
            record = ds.cache.ensure(sid, ds.paths[sid])
            feature = ds.cache._load(record["key"], record["identity"])
            assert feature.ndim == 2 and feature.shape[1] == 768 and torch.isfinite(feature).all()
            checksums[sid] = tensor_sha(feature)
            lengths[sid] = feature.shape[0]
            records.append({**record, "split": row["split"], "label": row["label"],
                            "feature_sha256": checksums[sid]})
            if i % 16 == 0 or i == len(ds.rows):
                print(model, f"{i}/{len(ds.rows)}", "stats", ds.cache.stats,
                      "seconds", round(time.perf_counter() - start, 1), flush=True)
        extraction_stats = dict(ds.cache.stats)
        first_forwards = CountedFeatures.forwards
        assert first_forwards == extraction_stats["extractions"]
        # Independently repeat a small set of real-audio forwards, including min/max lengths.
        selected = {ds.ids(split)[0] for split in ("train", "val", "test")}
        selected.update((min(lengths, key=lengths.get), max(lengths, key=lengths.get)))
        live = ds.cache._extractor or CountedFeatures(model=model)
        reference = []
        for sid in sorted(selected):
            features, mask = live.extract([ds.paths[sid]], layer=args.layer)
            assert features.shape[1] == lengths[sid] and mask.all()
            assert tensor_sha(features[0]) == checksums[sid]
            reference.append({"sample_id": sid, "valid_frames": lengths[sid], "max_abs_diff": 0.0})

        # Reopen the cache and guard both encoder construction and forward execution.
        cached = LA384Features(model, args.layer, args.data_dir, args.cache_dir, cache_only=True)
        split_report = {}
        with patch.object(SpeechFeatures, "forward_one", side_effect=forbidden):
            second = cached.cache.ensure_many([(row["sample_id"], cached.paths[row["sample_id"]])
                                               for row in cached.rows])
            assert all(record["hit"] for record in second)
            second_pass_stats = dict(cached.cache.stats)
            for split in ("train", "val", "test"):
                seen, max_frames = [], 0
                for batch in cached.iter_batches(split, batch_size=8):
                    x, mask, labels = batch["features"], batch["frame_mask"], batch["label"]
                    assert x.dtype == torch.float32 and mask.dtype == torch.bool and labels.dtype == torch.long
                    assert x.shape[:2] == mask.shape and x.shape[-1] == 768
                    assert not x.requires_grad and not torch.is_inference(x)
                    assert torch.isfinite(x).all() and torch.count_nonzero(x[~mask]) == 0
                    for i, sid in enumerate(batch["sample_ids"]):
                        assert int(mask[i].sum()) == lengths[sid]
                        assert tensor_sha(x[i, mask[i]]) == checksums[sid]
                        assert labels[i].item() == cached.by_id[sid]["label"]
                        assert batch["metadata"][i]["sample_id"] == sid
                    max_frames = max(max_frames, x.shape[1])
                    seen.extend(batch["sample_ids"])
                assert seen == cached.ids(split)
                split_report[split] = {"samples": len(seen), "max_batch_shape": [8, max_frames, 768],
                    "bonafide": sum(cached.by_id[sid]["label"] == 0 for sid in seen),
                    "spoof": sum(cached.by_id[sid]["label"] == 1 for sid in seen),
                    "frame_sum": sum(lengths[sid] for sid in seen), "id_label_order_pass": True}
            ids = [cached.ids("train")[-1], cached.ids("train")[0], cached.ids("train")[-1]]
            reordered = cached.batch(ids)
            assert reordered["sample_ids"] == ids
            assert torch.equal(reordered["features"][0], reordered["features"][2])
        assert cached.cache.stats["extractions"] == cached.cache.stats["encoder_constructions"] == 0
        entry = {"status": "PASS", "checkpoint": ds.cache.checkpoint,
                 "cache_directory": str(ds.cache.directory), "cache_index": str(ds.cache.index_path),
                 "manifest_sha256": file_sha256(ds.manifest_path),
                 "cache_identity": ds.cache.identity_config, "samples": len(records),
                 "first_pass_stats": extraction_stats, "first_pass_encoder_forwards": first_forwards,
                 "second_pass_stats": second_pass_stats, "cache_hit_encoder_forwards": 0,
                 "all_cached_tensors_exactly_equal": True, "finite_and_zero_padding_pass": True,
                 "reordered_duplicate_ids_pass": True, "live_reference_checks": reference,
                 "valid_frames_min": min(lengths.values()), "valid_frames_max": max(lengths.values()),
                 "feature_bytes": sum(lengths.values()) * 768 * 4,
                 "splits": split_report, "elapsed_seconds": time.perf_counter() - start,
                 "parameters_frozen": all(not p.requires_grad for p in live.model.parameters()),
                 "model_eval": not live.model.training, "loading_info": live.loading_info}
        result["models"][model] = entry
        write_json(f"la384_cache_manifest_{model}.json", {"dataset": "LA384-v1", "model": model,
                   "layer": args.layer, "records": records})
        write_json(args.report, result)
        print(model, "PASS: 384 cached; second-pass encoder forwards=0; valid frame range",
              min(lengths.values()), max(lengths.values()), flush=True)
        del ds, cached, live
    result["status"] = "PASS"
    write_json(args.report, result)
    print("ALL PASS; report:", args.report.resolve(), flush=True)


if __name__ == "__main__":
    main()

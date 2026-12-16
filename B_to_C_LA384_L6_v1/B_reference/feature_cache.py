"""Per-sample frozen feature cache; offline checkpoints only.

ensure_many([(sample_id, wav_path), ...]) populates the cache.
read_batch([sample_id, ...]) returns a dict: sample_ids, features, frame_mask.
Audio fingerprints are rechecked on reads; changed audio is re-extracted.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile

import soundfile as sf
import torch
import transformers
from transformers.utils.hub import cached_file

import speech_features
from speech_features import SpeechFeatures, pad_features


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def key_for(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".writing-", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class FeatureCache:
    """A small, single-writer cache. Each model/layer/pipeline has its own ID index.

    No encoder is constructed on an unchanged cache hit. Unknown IDs raise KeyError;
    register them with ensure_many first. Source WAVs must remain available for
    fingerprint verification. Writers should be serialized (no multiwriter index merge).
    """
    PREPROCESSING_VERSION = "mono16k-checkpoint-processor-individual-forward-v1"

    def __init__(self, cache_dir, model="wavlm", layer=6, *,
                 preprocessing_version=PREPROCESSING_VERSION, extractor_factory=SpeechFeatures):
        if model not in SpeechFeatures.CHECKPOINTS:
            raise ValueError("model must be wavlm or wav2vec2")
        SpeechFeatures.check_layers((layer,))
        if not isinstance(preprocessing_version, str) or not preprocessing_version:
            raise ValueError("preprocessing_version must be nonempty")
        self.model_name, self.layer = model, layer
        self.checkpoint = SpeechFeatures.CHECKPOINTS[model][0]
        config_path = Path(cached_file(self.checkpoint, "config.json", local_files_only=True))
        processor_path = Path(cached_file(self.checkpoint, "preprocessor_config.json", local_files_only=True))
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.identity_config = {
            "schema": 1, "checkpoint": self.checkpoint, "checkpoint_revision": config_path.parent.name,
            "model_config_sha256": file_sha256(config_path), "layer": layer,
            "preprocessing_version": preprocessing_version,
            "preprocessor_config_sha256": file_sha256(processor_path),
            "extraction_source_sha256": file_sha256(speech_features.__file__),
            "versions": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                         "soundfile": sf.__version__},
        }
        self.directory = Path(cache_dir).resolve() / key_for(self.identity_config)
        self.index_path = self.directory / "index.json"
        self.extractor_factory = extractor_factory
        self._extractor = None
        self.stats = {"hits": 0, "misses": 0, "encoder_constructions": 0, "extractions": 0}

    def _index(self):
        if not self.index_path.exists():
            return {}
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _frame_length(self, samples):
        length = int(samples)
        for kernel, stride in zip(self.config["conv_kernel"], self.config["conv_stride"]):
            length = (length - kernel) // stride + 1
        return length

    def _identity(self, sample_id, audio_path):
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("sample_id must be a nonempty string")
        info = sf.info(audio_path)
        if info.samplerate != 16000 or info.channels != 1 or self._frame_length(info.frames) < 1:
            raise ValueError("Expected a sufficiently long 16 kHz mono WAV")
        return {**self.identity_config, "sample_id": sample_id,
                "audio_sha256": file_sha256(audio_path), "audio_samples": info.frames}

    def _load(self, key, identity):
        payload = torch.load(self.directory / f"{key}.pt", map_location="cpu", weights_only=True)
        if payload["identity"] != identity:
            raise ValueError("Cache identity mismatch")
        features = payload["features"]
        expected = (self._frame_length(identity["audio_samples"]), self.config["hidden_size"])
        if (not isinstance(features, torch.Tensor) or tuple(features.shape) != expected
                or features.dtype != torch.float32 or not torch.isfinite(features).all()
                or features.requires_grad):
            raise ValueError("Invalid cached feature tensor")
        return features

    def ensure(self, sample_id, audio_path):
        audio_path = Path(audio_path).resolve()
        identity = self._identity(sample_id, audio_path)
        key = key_for(identity)
        path = self.directory / f"{key}.pt"
        hit = path.exists()
        if hit:
            self._load(key, identity)  # Reject corrupt or incompatible entries explicitly.
            self.stats["hits"] += 1
        else:
            if self._extractor is None:
                self._extractor = self.extractor_factory(model=self.model_name)
                self.stats["encoder_constructions"] += 1
            features, mask = self._extractor.extract([audio_path], layer=self.layer)
            features = features[0, mask[0]].detach().cpu().contiguous()
            if self._identity(sample_id, audio_path) != identity:
                raise RuntimeError("Audio changed during extraction; retry after the writer finishes")
            atomic_write(path, lambda temporary: torch.save({"identity": identity, "features": features}, temporary))
            self._load(key, identity)
            self.stats["misses"] += 1
            self.stats["extractions"] += 1
        record = {"sample_id": sample_id, "key": key, "audio_path": str(audio_path),
                  "identity": identity, "valid_frames": self._frame_length(identity["audio_samples"])}
        index = self._index()
        if index.get(sample_id) != record:
            index[sample_id] = record
            atomic_write(self.index_path, lambda temporary: temporary.write_text(
                json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"))
        return {**record, "hit": hit, "cache_path": str(path)}

    def ensure_many(self, samples):
        return [self.ensure(sample_id, audio_path) for sample_id, audio_path in samples]

    def read_batch(self, sample_ids):
        ids = list(sample_ids)
        if not ids:
            raise ValueError("At least one sample ID is required")
        index = self._index()
        missing = [sample_id for sample_id in ids if sample_id not in index]
        if missing:
            raise KeyError(f"Register IDs with ensure_many first: {missing}")
        tensors = []
        for sample_id in ids:
            record = self.ensure(sample_id, index[sample_id]["audio_path"])
            tensors.append(self._load(record["key"], record["identity"]))
        features, frame_mask = pad_features(tensors)
        return {"sample_ids": ids, "features": features, "frame_mask": frame_mask}

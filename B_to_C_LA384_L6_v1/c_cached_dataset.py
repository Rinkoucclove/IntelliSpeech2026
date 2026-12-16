"""Portable, read-only LA384 feature snapshots. No encoders/Hugging Face needed."""
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


class CachedLA384Dataset(Dataset):
    def __init__(self, model="wavlm", split="train", package_dir=None):
        self.root = Path(package_dir or Path(__file__).parent).resolve()
        if model not in ("wavlm", "wav2vec2") or split not in ("train", "val", "test"):
            raise ValueError("Choose wavlm/wav2vec2 and train/val/test")
        manifest = json.loads((self.root / f"manifests/{model}.json").read_text(encoding="utf-8"))
        if manifest["dataset"] != "LA384-v1" or manifest["layer"] != 6:
            raise ValueError("Expected the LA384-v1 layer-6 snapshot")
        self.rows = [r for r in manifest["records"] if r["split"] == split]
        if not self.rows or len({r["sample_id"] for r in self.rows}) != len(self.rows):
            raise ValueError("Empty split or duplicate IDs")

    def __len__(self):
        return len(self.rows)

    def _path(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Out-of-package path")
        return path

    def __getitem__(self, index):
        row = self.rows[index]
        audio = self._path(row["audio_file"])
        if hashlib.sha256(audio.read_bytes()).hexdigest() != row["identity"]["audio_sha256"]:
            raise ValueError("Audio snapshot changed; ask B to rebuild")
        payload = torch.load(self._path(row["feature_file"]), map_location="cpu", weights_only=True)
        x = payload["features"]
        if payload["identity"] != row["identity"]:
            raise ValueError("Feature identity mismatch")
        if (x.dtype != torch.float32 or tuple(x.shape) != (row["valid_frames"], 768)
                or not torch.isfinite(x).all() or x.requires_grad):
            raise ValueError("Invalid feature tensor")
        if hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() != row["feature_sha256"]:
            raise ValueError("Feature snapshot changed; ask B to rebuild")
        return {"features": x, "label": row["label"], "sample_id": row["sample_id"]}


def collate_cached(samples):
    lengths = torch.tensor([sample["features"].shape[0] for sample in samples])
    x = pad_sequence([sample["features"] for sample in samples], batch_first=True)
    mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
    return {"features": x, "frame_mask": mask,
            "label": torch.tensor([sample["label"] for sample in samples], dtype=torch.long),
            "sample_ids": [sample["sample_id"] for sample in samples]}


def masked_mean(x, mask):
    return (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)

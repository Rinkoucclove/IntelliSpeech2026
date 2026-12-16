"""Frozen classification heads for layer-6 feature batches."""
from pathlib import Path

import torch
from torch import nn

if __package__:
    from .classifier import SpeechClassifier
else:
    from classifier import SpeechClassifier

ROOT = Path(__file__).resolve().parent
BACKBONES = {"wav2vec2": "facebook/wav2vec2-base", "wavlm": "microsoft/wavlm-base"}
HEADS = ("mean_mlp", "mean_linear", "segment_linear", "attention_linear",
         "attention_mlp", "stats_linear", "stats_mlp")


class Detector(nn.Module):
    def __init__(self, backbone="wav2vec2", head="mean_mlp", seeds=(42, 43, 44),
                 checkpoints=ROOT / "results" / "checkpoints"):
        super().__init__()
        if backbone not in BACKBONES or head not in HEADS:
            raise ValueError((backbone, head))
        self.backbone, self.head = backbone, head
        self.models = nn.ModuleList()
        self.seeds = tuple(seeds)
        if not self.seeds or len(self.seeds) != len(set(self.seeds)):
            raise ValueError("Provide one or more distinct seeds")
        for seed in self.seeds:
            if type(seed) is not int:
                raise TypeError("Expected an integer seed")
            name = f"{backbone}_{head}_{seed}"
            state = torch.load(Path(checkpoints) / (name + ".pt"),
                               map_location="cpu", weights_only=True)
            c = state["config"]
            if (c["run_id"], c["model"], c["checkpoint"], c["layer"], c["experiment"], c["seed"]) != (
                    name, backbone, BACKBONES[backbone], 6, head, seed):
                raise ValueError(f"Incompatible checkpoint: {name}")
            model = SpeechClassifier(768, c["pooling"], c["classifier"], c["hidden"])
            model.load_state_dict(state["state"])
            self.models.append(model)
        self.requires_grad_(False)
        self.eval()

    @staticmethod
    def _check(x, mask):
        if x.ndim != 3 or x.shape[2] != 768 or not x.shape[0] or x.dtype != torch.float32:
            raise ValueError("Expected float32 [B,L,768]")
        if mask.shape != x.shape[:2] or mask.dtype != torch.bool or mask.device != x.device:
            raise ValueError("Expected bool [B,L] on feature device")
        if not mask.any(1).all() or (mask[:, 1:] & ~mask[:, :-1]).any():
            raise ValueError("Use non-empty sequences and right padding")
        if not (torch.isfinite(x).all(-1) | ~mask).all():
            raise ValueError("Non-finite feature")

    @torch.no_grad()
    def forward(self, features, frame_mask):
        self._check(features, frame_mask)
        return torch.stack([m(features, frame_mask) for m in self.models]).mean(0)

    @torch.no_grad()
    def score(self, features, frame_mask):
        logits = self(features, frame_mask)
        return logits[:, 1] - logits[:, 0]

    @torch.no_grad()
    def segment_scores(self, features, frame_mask):
        """Return [B,N] scores and mask. Invalid windows contain NaN."""
        if self.head != "segment_linear":
            raise ValueError("segment_scores requires segment_linear")
        self._check(features, frame_mask)
        pooled, valid = self.models[0].pool(features, frame_mask)
        logits = torch.stack([m.head(pooled) for m in self.models]).mean(0)
        scores = logits[..., 1] - logits[..., 0]
        return scores.masked_fill(~valid, float("nan")), valid

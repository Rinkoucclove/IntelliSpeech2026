import torch
from torch import nn


class FramePooling(nn.Module):
    def __init__(self, dim, mode="mean"):
        super().__init__()
        if mode not in {"mean", "stats", "attention"}:
            raise ValueError(f"Unknown pooling mode: {mode}")
        self.mode = mode
        self.output_dim = dim * (2 if mode == "stats" else 1)
        if mode == "attention":
            self.score = nn.Linear(dim, 1)

    def forward(self, features, mask):
        if features.ndim != 3 or mask.shape != features.shape[:2]:
            raise ValueError("Expected features [B,L,D] and mask [B,L]")
        if mask.dtype != torch.bool or not mask.any(dim=1).all():
            raise ValueError("Use a boolean mask with at least one valid frame per sample")
        valid = mask.unsqueeze(-1)
        frames = features.masked_fill(~valid, 0)
        if self.mode == "attention":
            scores = self.score(frames).masked_fill(~valid, -torch.inf)
            return (scores.softmax(dim=1) * frames).sum(dim=1)
        count = valid.sum(dim=1)
        mean = frames.sum(dim=1) / count
        if self.mode == "mean":
            return mean
        delta = (frames - mean.unsqueeze(1)).masked_fill(~valid, 0)
        std = (delta.square().sum(dim=1) / count + 1e-8).sqrt()
        return torch.cat([mean, std], dim=-1)


class SegmentPooling(nn.Module):
    """Return fixed-width window means and a validity mask for the windows."""
    def __init__(self, dim, width=50):
        super().__init__()
        self.output_dim = dim
        self.width = width

    def forward(self, features, mask):
        if mask.dtype != torch.bool or not mask.any(1).all():
            raise ValueError('Invalid frame mask')
        b, length, dim = features.shape
        pad = -length % self.width
        x = torch.nn.functional.pad(features.masked_fill(~mask[..., None], 0), (0,0,0,pad))
        total = x.reshape(b,-1,self.width,dim).sum(2)
        count = torch.nn.functional.pad(mask,(0,pad)).reshape(b,-1,self.width).sum(2)
        return total/count.clamp_min(1)[..., None], count > 0

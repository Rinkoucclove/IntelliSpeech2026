from torch import nn
if __package__:
    from .pooling import FramePooling, SegmentPooling
else:
    from pooling import FramePooling, SegmentPooling


class SpeechClassifier(nn.Module):
    def __init__(self, input_dim, pooling="mean", classifier="linear", hidden=128):
        super().__init__()
        self.pool = SegmentPooling(input_dim) if pooling == "segment" else FramePooling(input_dim, pooling)
        dim = self.pool.output_dim
        if classifier == "linear":
            self.head = nn.Linear(dim, 2)
        elif classifier == "mlp":
            self.head = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        else:
            raise ValueError(f"Unknown classifier: {classifier}")

    def forward(self, features, mask):
        return self.classify(self.pool(features, mask))

    def classify(self, pooled):
        if isinstance(self.pool, SegmentPooling):
            x, valid = pooled
            logits = self.head(x)
            score = (logits[..., 1]-logits[..., 0]).masked_fill(~valid, -float("inf"))
            idx = score.argmax(1)
            return logits.gather(1, idx[:, None, None].expand(-1,1,2)).squeeze(1)
        return self.head(pooled)

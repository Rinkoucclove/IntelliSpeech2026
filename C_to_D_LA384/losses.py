import torch
from torch import nn


def make_loss(kind, labels):
    if kind == 'ce':
        return nn.CrossEntropyLoss()
    if kind != 'weighted_ce':
        raise ValueError(kind)
    counts = torch.bincount(labels, minlength=2)
    if not counts.all():
        raise ValueError('Both classes must occur in train')
    # Average over examples, NOT the sum of weights within the current batch.
    criterion = nn.CrossEntropyLoss(weight=len(labels)/(2*counts.float()), reduction='none')
    return lambda logits, y: criterion(logits, y).mean()

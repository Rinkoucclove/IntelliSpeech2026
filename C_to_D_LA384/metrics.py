"""Binary ROC with spoof=1. Group ties and interpolate at FPR=FNR."""
import numpy as np


def metrics(labels, scores):
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    if y.shape != s.shape or y.ndim != 1 or set(y) != {0, 1} or not np.isfinite(s).all():
        raise ValueError('Need both classes and one finite score per label')
    order = np.argsort(-s, kind='stable')
    y, s = y[order], s[order]
    ends = np.r_[s[:-1] != s[1:], True]
    tpr = np.r_[0., np.cumsum(y)[ends]/y.sum()]
    fpr = np.r_[0., np.cumsum(1-y)[ends]/(1-y).sum()]
    auc = np.sum(np.diff(fpr)*(tpr[1:]+tpr[:-1])*0.5)
    eer = np.interp(0., fpr+tpr-1, fpr)
    return dict(auc=float(auc), eer=float(eer))

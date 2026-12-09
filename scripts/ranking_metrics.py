"""Ranking metrics for one scholar's eligible candidates, before thresholding."""
import operator

import numpy as np


def candidate_ranking(scores, labels, cutoffs=(10, 20, 50)):
    """Expect uniform ordering inside score ties for Recall@K, NDCG@K and MRR.

    AP groups equal scores at one threshold; ROC-AUC gives ties half credit.
    A scholar with no positives has undefined metrics. AUC also needs negatives.
    """
    scores, labels = np.asarray(scores), np.asarray(labels)
    if scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("scores and labels must be aligned one-dimensional arrays")
    if scores.dtype.kind not in "fiu" or not np.isfinite(scores).all():
        raise ValueError("scores must be finite real numbers")
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be binary")
    ks = tuple(operator.index(k) for k in cutoffs)
    if not ks or min(ks) < 1 or len(set(ks)) != len(ks):
        raise ValueError("cutoffs must be distinct positive integers")
    n = len(scores)
    positives = np.sort(scores[labels.astype(bool)])
    r = len(positives)
    result = dict.fromkeys([f"{metric}@{k}" for metric in ("recall", "ndcg") for k in ks]
                           + ["mrr", "ap", "auc"], np.nan)
    if not r:
        return result
    ordered = np.sort(scores)
    left = n - ordered.searchsorted(positives, side="right")  # number ranked strictly ahead
    right = n - ordered.searchsorted(positives, side="left")
    width = right - left
    discount = np.r_[0., np.cumsum(1. / np.log2(np.arange(2, min(max(ks), n) + 2)))]
    for k in ks:
        a, b = np.minimum(left, k), np.minimum(right, k)
        result[f"recall@{k}"] = np.mean((b - a) / width)
        result[f"ndcg@{k}"] = np.sum((discount[b] - discount[a]) / width) / discount[min(k, r)]

    # Distribution of the first positive's rank inside the highest positive tie.
    group = int(width[-1])
    hits = int(np.count_nonzero(positives == positives[-1]))
    offset = np.arange(group - hits + 1)
    mass = np.cumprod(np.r_[hits / group, (group - hits + 1 - offset[1:]) / (group - offset[1:])])
    result["mrr"] = np.sum(mass / (left[-1] + 1 + offset))
    result["ap"] = np.mean((r - positives.searchsorted(positives)) / right)
    if r < n:
        midranks = (left + 1 + right) / 2.
        result["auc"] = 1. - (midranks.sum() - r * (r + 1) / 2.) / (r * (n - r))
    return result

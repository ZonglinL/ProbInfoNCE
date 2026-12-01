import torch
from torch.nn import functional as F

from .config import OPTIMAL


EPSILON = 1e-6


def similarity(query, reference):
    query_features, query_scales = query
    reference_features, reference_scales = reference
    return (query_features @ reference_features.T) / (
        query_scales + reference_scales.T + EPSILON
    )


def normalize(embedding):
    features, scales = embedding
    return F.normalize(features.float(), dim=-1), scales.float()


def pair_loss(left, right):
    scores = similarity(left, right)
    labels = torch.arange(len(scores), device=scores.device)
    smoothing = OPTIMAL.label_smoothing
    contrastive = 0.5 * (
        F.cross_entropy(scores, labels, label_smoothing=smoothing)
        + F.cross_entropy(scores.T, labels, label_smoothing=smoothing)
    )
    return contrastive + 0.5 * OPTIMAL.scale_regularization * (
        left[1].mean() + right[1].mean()
    )


def prob_info_nce(original, reference, edited=None):
    original, reference = normalize(original), normalize(reference)
    original_reference = pair_loss(original, reference)
    if edited is None:
        return original_reference
    edited = normalize(edited)
    return (0.5 * original_reference + 0.5 * pair_loss(edited, reference)
            + 0.1 * pair_loss(original, edited))

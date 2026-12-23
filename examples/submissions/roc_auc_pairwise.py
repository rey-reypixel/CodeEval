"""Example submission: passes every obvious AUC test, then fails on ties,
single-class labels and scaling (it compares every positive with every negative)."""
import numpy as np


def roc_auc(y_true, scores):
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    return float((pos[:, None] > neg[None, :]).mean())

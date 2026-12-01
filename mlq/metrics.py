"""Classification and regression metrics, written out so each formula is visible."""
import math


def confusion_counts(y_true, y_pred, positive=1):
    tp = fp = tn = fn = 0
    for t, p in zip(y_true, y_pred, strict=True):
        if p == positive:
            tp += t == positive
            fp += t != positive
        else:
            fn += t == positive
            tn += t != positive
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def precision_recall_f1(y_true, y_pred, positive=1):
    c = confusion_counts(y_true, y_pred, positive)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def roc_auc(y_true, scores):
    """AUC = probability a random positive scores higher than a random negative (ties count 0.5).

    Computed with ranks (Mann-Whitney U), O(n log n).
    """
    pairs = sorted(zip(scores, y_true))
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:  # average ranks over tied scores
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUC needs both classes")
    rank_sum = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def log_loss(y_true, probs, eps=1e-15):
    total = 0.0
    for y, p in zip(y_true, probs, strict=True):
        p = min(max(p, eps), 1 - eps)  # clip so log(0) never happens
        total += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    return total / len(y_true)


def mse(y_true, y_pred):
    return sum((t - p) ** 2 for t, p in zip(y_true, y_pred, strict=True)) / len(y_true)


def r2_score(y_true, y_pred):
    mean = sum(y_true) / len(y_true)
    ss_res = sum((t - p) ** 2 for t, p in zip(y_true, y_pred, strict=True))
    ss_tot = sum((t - mean) ** 2 for t in y_true)
    return 1 - ss_res / ss_tot

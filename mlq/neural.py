"""Building blocks asked about in deep learning rounds: softmax, cross-entropy, attention, dropout."""
import math
import random


def softmax(logits):
    m = max(logits)  # subtract the max for numerical stability; result is unchanged
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def cross_entropy(logits, target_index):
    """Log-sum-exp form: never takes log of a tiny probability."""
    m = max(logits)
    lse = m + math.log(sum(math.exp(z - m) for z in logits))
    return lse - logits[target_index]


def softmax_cross_entropy_grad(logits, target_index):
    """d loss / d logits = softmax(logits) - one_hot(target)."""
    p = softmax(logits)
    p[target_index] -= 1
    return p


def relu(x):
    return max(0.0, x)


def matmul(A, B):
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*B)] for row in A]


def transpose(A):
    return [list(r) for r in zip(*A)]


def scaled_dot_product_attention(Q, K, V, causal=False):
    """softmax(Q K^T / sqrt(d_k)) V for one head. Q: n x d_k, K: m x d_k, V: m x d_v."""
    d_k = len(Q[0])
    scores = matmul(Q, transpose(K))
    out = []
    for i, row in enumerate(scores):
        row = [s / math.sqrt(d_k) for s in row]
        if causal:  # position i may only attend to positions <= i
            row = [s if j <= i else -math.inf for j, s in enumerate(row)]
        weights = softmax(row)
        out.append([sum(w * v[c] for w, v in zip(weights, V)) for c in range(len(V[0]))])
    return out


def dropout(xs, p, training=True, rng=random):
    """Inverted dropout: scale kept units by 1/(1-p) during training so inference needs no change."""
    if not training or p == 0:
        return list(xs)
    keep = 1 - p
    return [x / keep if rng.random() < keep else 0.0 for x in xs]


def batch_norm(xs, eps=1e-5):
    """Normalize one feature across a batch to zero mean, unit variance (before gamma/beta)."""
    mean = sum(xs) / len(xs)
    var = sum((x - mean) ** 2 for x in xs) / len(xs)
    return [(x - mean) / math.sqrt(var + eps) for x in xs]

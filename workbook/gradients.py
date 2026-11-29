"""CPU gradient oracles and deterministic training workloads."""

import numpy as np


def softmax_vjp(prob, upstream, lengths):
    result = np.zeros_like(prob)
    for r, length in enumerate(lengths):
        p = prob[r, :length].astype(np.float64)
        g = upstream[r, :length].astype(np.float64)
        result[r, :length] = p * (g - p @ g)
    return result


def softmax_grad_case(rng, rows, width):
    p = np.full((rows, width), np.nan, dtype=np.float32)
    g = rng.normal(size=p.shape).astype(np.float32)
    lengths = rng.integers(0, width + 1, rows, dtype=np.int32)
    lengths[::4] = 0
    lengths[1::4] = min(width, 1)
    lengths[2::4] = width
    for r, length in enumerate(lengths):
        if length:
            logits = rng.normal(size=length)
            weights = np.exp(logits - logits.max())
            p[r, :length] = weights / weights.sum()
        g[r, length:] = np.nan
    return (p, g, lengths), (softmax_vjp(p, g, lengths),)


def embedding_grad(ids, upstream, vocab):
    out = np.zeros((vocab, upstream.shape[1]), dtype=np.float32)
    valid = ids >= 0
    np.add.at(out, ids[valid], upstream[valid])
    return out


def embedding_case(rng, vocab, tokens, features):
    ids = rng.integers(-1, max(1, vocab - 1), tokens, dtype=np.int32)
    ids[::3] = 0
    ids[1::5] = -1
    if vocab == 0:
        ids[:] = -1
    g = rng.integers(-32, 33, (tokens, features)).astype(np.float32) / 8
    g[ids < 0] = np.nan
    return (ids, g), (embedding_grad(ids, g, vocab),)


def pool_grad(shape, winners, upstream):
    result = np.zeros(shape, dtype=np.float32)
    np.add.at(result.ravel(), winners.ravel(), upstream.ravel())
    return result


def pool_case(rng, height, width):
    image = rng.integers(-7, 8, (height, width))
    if height >= 5 and width >= 5:
        image[2, 2] = 99  # Four neighboring windows choose the same pixel.
    oh, ow = max(0, (height - 1) // 2), max(0, (width - 1) // 2)
    winners = np.empty((oh, ow), dtype=np.int32)
    g = rng.integers(-16, 17, (oh, ow)).astype(np.float32) / 4
    for y, x in np.ndindex(oh, ow):
        window = image[2*y:2*y+3, 2*x:2*x+3]
        dy, dx = np.unravel_index(window.argmax(), (3, 3))
        winners[y, x] = (2*y + dy) * width + 2*x + dx
    return (winners, g), (pool_grad(image.shape, winners, g),)

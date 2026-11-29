import triton
import triton.language as tl


@triton.jit
def solve(ids, upstream, dw, vocab, tokens, features, FEATURES: tl.constexpr, TOKENS: tl.constexpr):
    f = tl.program_id(0) * FEATURES + tl.arange(0, FEATURES)
    row = tl.program_id(1)
    acc = tl.full((FEATURES,), 0, tl.float32)
    for tile in range(tl.cdiv(tokens, TOKENS)):
        t = tile * TOKENS + tl.arange(0, TOKENS)
        match = tl.load(ids + t, t < tokens, -1) == row
        g = tl.load(upstream + t[:, None] * features + f[None, :],
                    match[:, None] & (f[None, :] < features), 0.)
        acc += tl.sum(g, 0)
    tl.store(dw + row * features + f, acc, f < features)

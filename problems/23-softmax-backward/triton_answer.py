import triton
import triton.language as tl


@triton.jit
def solve(prob, upstream, lengths, dx, rows, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    base = row * width
    valid = c < tl.load(lengths + row)
    p = tl.load(prob + base + c, valid, 0.)
    g = tl.load(upstream + base + c, valid, 0.)
    dot = tl.sum(p * g, 0)
    tl.store(dx + base + c, tl.where(valid, p * (g - dot), 0.), c < width)

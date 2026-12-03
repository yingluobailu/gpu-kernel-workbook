import triton
import triton.language as tl


@triton.jit
def solve(slots, gates, bank, residual, out, tokens, experts, capacity, width, BLOCK: tl.constexpr):
    t = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(residual + t * width + col, col < width, 0.)
    for b in tl.static_range(2):
        r = t * 2 + b
        slot = tl.load(slots + r)
        gate = tl.load(gates + r, slot >= 0, 0.)
        branch = tl.load(bank + slot * width + col, (slot >= 0) & (col < width), 0.)
        value += gate * branch
    tl.store(out + t * width + col, value, col < width)

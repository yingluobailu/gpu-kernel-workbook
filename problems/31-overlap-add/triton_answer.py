import triton
import triton.language as tl


@triton.jit
def solve(values, window, out, energy, samples, frames, width, hop, BLOCK: tl.constexpr):
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    centered = t + width // 2
    last = tl.minimum(centered // hop, frames - 1)
    total = tl.full((BLOCK,), 0, tl.float32)
    weight = tl.full((BLOCK,), 0, tl.float32)
    for back in range(tl.cdiv(width, hop)):
        f = last - back
        j = centered - f * hop
        valid = (t < samples) & (f >= 0) & (j < width)
        w = tl.load(window + j, valid, 0.)
        v = tl.load(values + f * width + j, valid, 0.)
        total += w * v
        weight += w * w
    tl.store(out + t, total / tl.where(weight > 0, weight, 1.), t < samples)
    tl.store(energy + t, weight, t < samples)

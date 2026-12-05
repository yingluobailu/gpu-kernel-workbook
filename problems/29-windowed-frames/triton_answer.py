import triton
import triton.language as tl


@triton.jit
def solve(signal, window, out, samples, frames, width, hop, BLOCK: tl.constexpr):
    f = tl.program_id(1)
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    t = f * hop + j - width // 2
    x = tl.load(signal + t, (j < width) & (t >= 0) & (t < samples), 0.)
    w = tl.load(window + j, j < width, 0.)
    tl.store(out + f * width + j, x * w, j < width)

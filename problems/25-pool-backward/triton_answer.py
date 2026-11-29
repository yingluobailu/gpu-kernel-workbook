import triton
import triton.language as tl


@triton.jit
def solve(winners, upstream, dx, height, width, BLOCK: tl.constexpr):
    pixel = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    y, x = pixel // width, pixel % width
    oh, ow = (height - 1) // 2, (width - 1) // 2
    acc = tl.full((BLOCK,), 0, tl.float32)
    for dy in tl.static_range(2):
        for dx_offset in tl.static_range(2):
            r, c = y // 2 - dy, x // 2 - dx_offset
            valid = (pixel < height * width) & (r >= 0) & (r < oh) & (c >= 0) & (c < ow)
            idx = r * ow + c
            winner = tl.load(winners + idx, valid, -1)
            acc += tl.load(upstream + idx, valid & (winner == pixel), 0.)
    tl.store(dx + pixel, acc, pixel < height * width)

import triton
import triton.language as tl


@triton.jit
def solve(owners, x, weights, bias, bank, tokens, experts, capacity, k, width, TILE: tl.constexpr):
    e = tl.program_id(2)
    row = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slot = e * capacity + row
    route = tl.load(owners + slot, row < capacity, -1)
    acc = tl.full((TILE, TILE), 0, tl.float32)
    for tile in range(tl.cdiv(k, TILE)):
        p = tile * TILE + tl.arange(0, TILE)
        a = tl.load(x + (route // 2)[:, None] * k + p[None, :], (route[:, None] >= 0) & (p[None, :] < k), 0.)
        b = tl.load(weights + (e * k + p[:, None]) * width + col[None, :],
                    (p[:, None] < k) & (col[None, :] < width), 0.)
        acc = tl.dot(a.to(tl.float16), b.to(tl.float16), acc)
    offset = tl.load(bias + e * width + col, col < width, 0.)
    result = tl.where(route[:, None] >= 0, tl.maximum(acc + offset[None, :], 0.), 0.)
    tl.store(bank + slot[:, None] * width + col[None, :], result, (row[:, None] < capacity) & (col[None, :] < width))

import triton
import triton.language as tl


@triton.jit
def solve(real, imag, out_r, out_i, rows, width, direction, SIZE: tl.constexpr, STAGES: tl.constexpr):
    row = tl.program_id(0) * SIZE
    j = tl.arange(0, SIZE)
    reverse = tl.full((SIZE,), 0, tl.int32)
    for bit in tl.static_range(STAGES):
        reverse = (reverse << 1) | ((j >> bit) & 1)
    re = tl.load(real + row + reverse)
    im = tl.load(imag + row + reverse)
    for stage in tl.static_range(STAGES):
        half = 1 << stage
        upper = (j & half) != 0
        partner_r = tl.gather(re, j ^ half, 0)
        partner_i = tl.gather(im, j ^ half, 0)
        ar, ai = tl.where(upper, partner_r, re), tl.where(upper, partner_i, im)
        br, bi = tl.where(upper, re, partner_r), tl.where(upper, im, partner_i)
        angle = (direction * 3.141592653589793 / half) * (j & (half - 1))
        c, s = tl.cos(angle), tl.sin(angle)
        vr, vi = c * br - s * bi, s * br + c * bi
        re, im = tl.where(upper, ar - vr, ar + vr), tl.where(upper, ai - vi, ai + vi)
    scale = tl.where(direction == 1, 1. / SIZE, 1.)
    tl.store(out_r + row + j, re * scale)
    tl.store(out_i + row + j, im * scale)

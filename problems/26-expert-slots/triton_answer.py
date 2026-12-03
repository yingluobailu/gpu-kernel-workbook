import triton
import triton.language as tl


@triton.jit
def solve(ids, slots, owners, tokens, experts, capacity, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    count = 0
    for tile in range(tl.cdiv(tokens * 2, BLOCK)):
        r = tile * BLOCK + lane
        mine = tl.load(ids + r, r < tokens * 2, -1) == e
        hits = mine.to(tl.int32)
        rank = count + tl.cumsum(hits, 0) - 1
        slot = e * capacity + rank
        tl.store(slots + r, tl.where(rank < capacity, slot, -1), mine)
        tl.store(owners + slot, r, mine & (rank < capacity))
        count += tl.sum(hits, 0)
    for tile in range(tl.cdiv(tl.maximum(capacity - count, 0), BLOCK)):
        pos = count + tile * BLOCK + lane
        tl.store(owners + e * capacity + pos, -1, pos < capacity)

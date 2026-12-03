extern "C" __global__ void solve(const int* ids, int* slots, int* owners, int tokens, int experts, int capacity) {
    const int e = blockIdx.x, lane = threadIdx.x, base = e * capacity;
    int count = 0;
    for (int start = 0; start < tokens * 2; start += 32) {
        const int r = start + lane;
        const bool mine = r < tokens * 2 && ids[r] == e;
        const unsigned mask = __ballot_sync(0xffffffffu, mine);
        if (mine) {
            const int rank = count + __popc(mask & ((1u << lane) - 1u));
            slots[r] = rank < capacity ? base + rank : -1;
            if (rank < capacity) owners[base + rank] = r;
        }
        count += __popc(mask);
    }
    for (int i = count + lane; i < capacity; i += 32) owners[base + i] = -1;
}

extern "C" __global__ void solve(const int* ids, const float* upstream, float* dw,
                                 int vocab, int tokens, int features) {
    const int row = blockIdx.y;
    const int f = blockIdx.x * 32 + threadIdx.x;
    if (f >= features) return;
    float sum = 0.f;
    for (int t = 0; t < tokens; ++t)
        if (ids[t] == row) sum += upstream[t * features + f];
    dw[row * features + f] = sum;
}

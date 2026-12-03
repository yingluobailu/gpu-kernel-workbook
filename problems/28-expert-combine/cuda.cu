extern "C" __global__ void solve(const int* slots, const float* gates, const float* bank, const float* residual,
                                 float* out, int tokens, int experts, int capacity, int width) {
    const int t = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float value = residual[t * width + col];
    for (int b = 0; b < 2; ++b) {
        const int r = 2 * t + b, slot = slots[r];
        if (slot >= 0) value += gates[r] * bank[slot * width + col];
    }
    out[t * width + col] = value;
}

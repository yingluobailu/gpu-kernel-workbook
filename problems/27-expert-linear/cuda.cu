extern "C" __global__ void solve(const int* owners, const float* x, const float* weights, const float* bias,
                                 float* bank, int tokens, int experts, int capacity, int k, int width) {
    const int e = blockIdx.z, row = blockIdx.y * 16 + threadIdx.y, col = blockIdx.x * 16 + threadIdx.x;
    const int slot = e * capacity + row;
    const int route = row < capacity ? owners[slot] : -1;
    __shared__ float a[16][16], b[16][16];
    float sum = 0.f;
    for (int base = 0; base < k; base += 16) {
        const int p = base + threadIdx.x, q = base + threadIdx.y;
        a[threadIdx.y][threadIdx.x] = route >= 0 && p < k ? x[(route / 2) * k + p] : 0.f;
        b[threadIdx.y][threadIdx.x] = q < k && col < width ? weights[(e * k + q) * width + col] : 0.f;
        __syncthreads();
        for (int i = 0; i < 16; ++i) sum += a[threadIdx.y][i] * b[i][threadIdx.x];
        __syncthreads();
    }
    if (row < capacity && col < width)
        bank[slot * width + col] = route >= 0 ? fmaxf(0.f, sum + bias[e * width + col]) : 0.f;
}

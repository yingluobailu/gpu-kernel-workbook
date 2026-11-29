extern "C" __global__ void solve(const float* prob, const float* upstream, const int* lengths,
                                 float* dx, int rows, int width) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const int base = row * width, length = lengths[row];
    float dot = 0.f;
    for (int c = lane; c < length; c += blockDim.x)
        dot += prob[base + c] * upstream[base + c];
    __shared__ float sums[128];
    sums[lane] = dot;
    __syncthreads();
    for (int step = 64; step; step /= 2) {
        if (lane < step) sums[lane] += sums[lane + step];
        __syncthreads();
    }
    for (int c = lane; c < width; c += blockDim.x)
        dx[base + c] = c < length ? prob[base + c] * (upstream[base + c] - sums[0]) : 0.f;
}

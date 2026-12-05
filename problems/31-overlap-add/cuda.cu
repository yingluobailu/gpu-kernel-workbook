extern "C" __global__ void solve(const float* values, const float* window, float* out, float* energy,
                                 int samples, int frames, int width, int hop) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= samples) return;
    const int centered = t + width / 2;
    const int last = min(frames - 1, centered / hop);
    float sum = 0, weight = 0;
    for (int f = last; f >= 0; --f) {
        const int j = centered - f * hop;
        if (j >= width) break;
        const float w = window[j];
        sum += values[f * width + j] * w;
        weight += w * w;
    }
    out[t] = weight > 0 ? sum / weight : 0;
    energy[t] = weight;
}

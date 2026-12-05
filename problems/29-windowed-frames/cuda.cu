extern "C" __global__ void solve(const float* signal, const float* window, float* out,
                                 int samples, int frames, int width, int hop) {
    const int f = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= width) return;
    const int t = f * hop + j - width / 2;
    out[f * width + j] = (t >= 0 && t < samples) ? signal[t] * window[j] : 0.0f;
}

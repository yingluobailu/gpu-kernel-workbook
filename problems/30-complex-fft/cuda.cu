extern "C" __global__ void solve(const float* real, const float* imag, float* out_r, float* out_i,
                                 int rows, int width, int direction) {
    __shared__ float re[1024], im[1024];
    const int row = blockIdx.x * width;
    const int bits = 31 - __clz(width);
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const int src = bits ? __brev((unsigned)j) >> (32 - bits) : 0;
        re[j] = real[row + src];
        im[j] = imag[row + src];
    }
    __syncthreads();
    for (int half = 1; half < width; half *= 2) {
        for (int pair = threadIdx.x; pair < width / 2; pair += blockDim.x) {
            const int k = pair % half;
            const int a = (pair / half) * (2 * half) + k, b = a + half;
            const float angle = direction * 3.14159265358979323846f * k / half;
            float s, c;
            sincosf(angle, &s, &c);
            const float vr = c * re[b] - s * im[b], vi = s * re[b] + c * im[b];
            const float ur = re[a], ui = im[a];
            re[a] = ur + vr;
            im[a] = ui + vi;
            re[b] = ur - vr;
            im[b] = ui - vi;
        }
        __syncthreads();
    }
    const float scale = direction == 1 ? 1.0f / width : 1.0f;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        out_r[row + j] = re[j] * scale;
        out_i[row + j] = im[j] * scale;
    }
}

extern "C" __global__ void solve(const int* winners, const float* upstream, float* dx, int height, int width) {
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= height * width) return;
    const int y = pixel / width, x = pixel % width;
    const int oh = (height - 1) / 2, ow = (width - 1) / 2;
    float sum = 0.f;
    for (int r = max(0, (y - 1) / 2); r <= min(oh - 1, y / 2); ++r) {
        for (int c = max(0, (x - 1) / 2); c <= min(ow - 1, x / 2); ++c) {
            const int window = r * ow + c;
            if (winners[window] == pixel) sum += upstream[window];
        }
    }
    dx[pixel] = sum;
}

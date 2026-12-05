# 30 · 在线程块内计算复数 FFT 与逆变换

一批音频帧即将进入频域。请给每一行独立实现基 2 快速傅里叶变换。学习目标是在一次 GPU 启动中完成一行的全部蝶形运算，并把输出还原为自然频率顺序。

`solve(real, imag, out_r, out_i, rows, width, direction)`。前四个参数为连续 float32 矩阵，形状都是 (rows, width)。最后三个参数为 int32。width 是 1 到 1024 的二次幂，rows 可以为零。方向 −1 表示正变换，+1 表示逆变换。

对一行长度 N 的复数 z，输出第 k 项为 `sum(z[j] * exp(direction * 2πi * j*k/N))`；逆变换再除以 N。所有 N 个频点都要写出。正变换示例：[0,1,0,0] 得到 [1,−i,−1,i]。复输入 [1,i,−1,−i] 的结果只在下标 1 为 4。这两个例子能分别暴露符号错误和频点顺序错误。评测逐一核对实部、虚部，绝对容差为 5e−5，相对容差为 2e−5。

先按下标低位到高位翻转读入顺序，再进行 log₂(N) 轮蝶形。每次把上、下半组同位置配成一对，给下半组乘旋转因子，再做复数加减。CUDA 答案用一个 128 线程块处理一行，在共享内存中交换，每轮完成后同步；Triton 答案用一个 program 处理一行，通过 `tl.gather` 读取伙伴的实部和虚部。变换长度为 1 时直接返回输入。每行工作量为 O(N log N)。

```sh
python -m workbook.judge check 30 --backend both
python -m workbook.judge check 30 --backend triton --case 9
```

[CUDA 答案](cuda.cu) · [Triton 答案](triton_answer.py) · [NumPy 的 DFT 约定](https://numpy.org/doc/stable/reference/routines.fft.html) · [Triton gather](https://triton-lang.org/main/python-api/generated/triton.language.gather.html)

# 29 · 把波形切成居中的加窗帧

录音开头就有一个短脉冲。频谱分析要让第一帧的中心对准它，同时保留该帧完整的窗宽。请把一维信号转换成可直接送入批量 FFT 的行主序矩阵。

`solve(signal, window, out, samples, frames, width, hop)`。三个数组是连续 float32，四个标量是 int32。`signal` 有 samples 个采样，`window` 有 width 个系数，`out` 的形状为 (frames, width)。width、hop 均大于零。输入信号与窗系数有限，帧数由调用方指定，可以为零或超出信号末尾。

第 f 帧的第 j 项对应 `t = f * hop + j - floor(width / 2)`。若 t 落在信号内，写入 `signal[t] * window[j]`；否则写零。偶数窗宽时中心在下标 width/2。例：signal=[2,3,5]，window=[1,2,3,4]，hop=2，前三帧依次为 [0,0,6,12]、[2,6,15,0] 和 [5,0,0,0]。

每个块负责一帧中连续的 128 个窗位置。分别判断帧内写入范围和原始信号读取范围。评测覆盖空信号但仍需写出多帧、奇偶窗宽、hop 大于窗宽，以及超过一个线程块的窗。

```sh
python -m workbook.judge start 29 --backend cuda
python -m workbook.judge check 29 --backend both
```

[CUDA 答案](cuda.cu) · [Triton 答案](triton_answer.py) · [下一题：复数 FFT](../30-complex-fft/)

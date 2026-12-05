# 31 · 用重叠相加重建波形

一段录音已经被切帧、加窗并经过频域处理。现在拿到逆 FFT 返回的实数帧，需要合成指定长度的波形。重叠帧数量会随采样位置变化；处理不当会让信号在帧边缘忽大忽小。

`solve(values, window, out, energy, samples, frames, width, hop)`。values 是 (frames, width) 的连续 float32 矩阵，window 长 width，out 和 energy 各长 samples，均为 float32。四个标量是 int32，width 与 hop 为正。values 已包含分析窗的效果，合成时再使用同一张窗表。

对时间 t，找出所有满足 `0 ≤ j = t + floor(width/2) − f*hop < width` 的有效帧 f。写入 `energy[t] = sum(window[j]²)`。若能量大于零，写入 `out[t] = sum(values[f,j] * window[j]) / energy[t]`；没有帧覆盖或所有窗系数为零时，两项都写精确零。

例：两帧 values=[[99,4,7],[3,6,8]]，window=[1,2,0]，hop=2。取 5 个输出得到 energy=[4,1,4,0,0]、out=[2,3,3,0,0]。最后两项分别对应窗值为零和没有帧覆盖。评测使用可精确累加的窗系数，核对每个能量值；非零能量处的归一化输出使用 2e−6 的绝对与相对容差。

让每个线程负责一个输出采样，从最后一个可能覆盖它的帧往前收集贡献，可以避免多个帧同时写同一输出。每个采样最多有 ceil(width/hop) 个候选帧。CPU 对照则从每一帧出发，把贡献累加到一段连续的输出上。

```sh
python -m workbook.judge check 31 --backend both
python -m workbook.audio_lab
```

[CUDA 答案](cuda.cu) · [Triton 答案](triton_answer.py) · [SciPy 对重叠相加与分母的说明](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.istft.html)

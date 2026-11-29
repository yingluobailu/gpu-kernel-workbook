# 25 · 重叠最大池化的梯度回传

在单通道图像上做 3×3 最大池化，步长为 2，使用完全落在图像内的窗口。前向已为每个窗口保存获胜像素的一维行优先下标。把所有窗口的上游梯度送回像素，累加共享一个获胜位置的窗口。

`solve(winners, upstream, dx, height, width)`。输出 dx 是 height × width 的连续 float32 矩阵。窗口矩阵形状为 `max(0,(height−1)//2) × max(0,(width−1)//2)`。winners 为 int32，upstream 为 float32，两者都按窗口行优先排列。维度为 int32。平局已由前向确定，使用保存的下标。每个没有获胜的像素写零。上游梯度为小范围的四分之一整数倍，按精确值判定。

例如 5×5 图像的中心像素下标为 12，四个窗口可以同时选择它。窗口梯度为 `[[1,-2],[4,3]]` 时，dx 只有中心为 6。对于高度为 2 的图像，窗口数为零，但所有输出仍须写入。

CUDA 与 Triton 都把工作分配给输入像素，每块处理 128 个连续像素。一个像素在每个坐标轴上最多落入两个窗口，只需检查最多四个保存的下标。每个像素独占其输出，无需原子加法。CPU 对照沿反方向遍历窗口并累加贡献。可以用第 5 个用例验证四个窗口重叠的情形。

`python -m workbook.judge check 25 --backend both`

[CUDA](cuda.cu) · [Triton](triton_answer.py) · [PyTorch MaxPool2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)

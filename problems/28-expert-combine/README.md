# 28 · 合并两路专家输出并加回残差

每个 token 从 residual 的一行开始，对两个获准的路由依次累加 `gate × bank[slot]`。沿用原始权重。被丢弃的分支可能带 NaN 权重，必须跳过。两条都被丢弃时输出该 token 的残差。

`solve(slots, gates, bank, residual, out, tokens, experts, capacity, width)`。slots 是 (tokens,2) 的 int32 表，−1 表示丢弃，其余是有效全局槽号。gates 为同形 float32。bank 将上一题输出展平为 (experts×capacity,width)，residual 和 out 均为 (tokens,width)。四个标量均为 int32。测试使用可精确计算的小分数。

例如 slots=[1,−1]，gates=[0.5,NaN]，bank[1]=[4,2]，residual=[−1,1]，输出应为 [1,2]。直接乘零无法消除 NaN。

CUDA 每个块负责一个 token 的 128 个连续输出特征，在地址计算前检查槽位。Triton 的 BLOCK=128，在加载权重和专家值时都屏蔽被丢弃的分支。每个输出元素由一个线程或 lane 完成累加。

`python -m workbook.judge check 28 --backend both`

从仓库根目录运行 `python -m workbook.moe` 可串联第 26–28 题。三个 kernel 在显卡上传递中间结果，结束后再读回路由表、专家输出和最终结果进行核对。增加 `--sweep` 可以比较均衡与热点路由在相同容量下丢弃的分支数。

[CUDA](cuda.cu) · [Triton](triton_answer.py) · [稀疏门控混合专家论文](https://arxiv.org/abs/1701.06538)

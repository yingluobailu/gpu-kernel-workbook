# 27 · 按槽位执行专家线性层

使用上一题的 owners 表，把 token 输入送到对应专家。对有效槽位 (e,j)，用 `t=owners[e,j]//2` 找到输入，写入 `ReLU(x[t] @ weights[e] + bias[e])`。空槽位整行写零。

`solve(owners, x, weights, bias, bank, tokens, experts, capacity, k, width)`。owners 为 int32，形状是 (experts,capacity)。其余缓冲区为 float32，依次为 (tokens,k)、(experts,k,width)、(experts,width) 和 (experts,capacity,width)，均按行连续。五个维度为 int32。测试输入为可精确表示的小分数。当 k 为零，有效槽仍须输出截断后的偏置。

例如两个槽的 owners 为 `[2,-1]`，路由 2 来自 token 1。若 x[1]=[2,-1]、专家权重为单位矩阵、偏置为 [1,2]，输出两行分别为 [3,1] 和 [0,0]。

CUDA 使用 16×16 线程块，把间接读取的 token 子块和该专家的权重子块装入共享内存。边界线程参与同步。Triton 使用同样的输出分块和 TILE=16，用带掩码的 gather 准备左操作数，以 FP32 累加块乘，最后同时处理偏置、激活和空槽位。

`python -m workbook.judge check 27 --backend both`

[CUDA](cuda.cu) · [Triton](triton_answer.py) · [下一步：加权合并](../28-expert-combine/)

# 26 · 专家容量有限时，哪些路由被接收？

每个 token 给出两个合法专家编号。按 token 顺序先处理分支 0，再处理分支 1。每位专家只接收最早的 capacity 条。两个分支可以选择同一位专家，各占一个位置。

`solve(ids, slots, owners, tokens, experts, capacity)` 的缓冲区和标量均为 int32。ids 和 slots 形状为 (tokens,2)，owners 为 (experts,capacity)。若展平的路由号 r 被专家 e 接收到局部位置 j，写入 slots[r]=e×capacity+j 和 owners[e,j]=r。溢出的路由以及未用的专家位置都写 −1。

例如 capacity=1，ids 为 `[[1,0],[0,1]]`，则 slots 为 `[[1,0],[-1,-1]]`，owners 为 `[[1],[0]]`。先试试空输入和容量为零的情况，观察此时哪个输出仍有元素需要写。

CUDA 每个专家使用一个 warp。ballot 标出当前窗口的命中项，统计本 lane 前方的置位数即可得到窗口内排名。Triton 用 BLOCK=128 的前缀和求排名。两种解法都把前面窗口的命中数带入下一窗，写出稳定且互逆的两张表。

`python -m workbook.judge check 26 --backend both`

[CUDA](cuda.cu) · [Triton](triton_answer.py) · [下一步：专家计算](../27-expert-linear/)

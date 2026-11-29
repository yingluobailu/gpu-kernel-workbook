# 24 · 重复词元的嵌入表梯度

前向查表为每个 token 复制一行向量。反向传播要将每个上游梯度累加回来源行。例如 ids 为 `[2,-1,2,0]`，单列梯度为 `[3,NaN,-1,4]`，词表共四行时，表梯度应为 `[4,0,2,0]`。

`solve(ids, upstream, dw, vocab, tokens, features)`。ids 为 tokens 个 int32，每项为 −1 或有效的词表行号。upstream 是 tokens × features 的连续 float32 矩阵，dw 是 vocab × features 的连续 float32 矩阵。三个标量为 int32。−1 表示 padding，该行梯度可含 NaN。没有出现的词元也须写零。有效输入是小范围的八分之一整数倍，本题要求精确匹配。

CUDA 每个 warp 负责一个词表行的 32 个特征。相邻线程读同一 token 的相邻特征，并仅在 ID 匹配时累加。Triton 每个程序负责相同的输出区域，按 TOKENS=32 分块，沿 token 维归约，FEATURES=32。所有输出只由一个块写入。这种做法会为每个词表行扫描一遍 ID，题目针对小词表和重复 ID 的情形。CPU 对照使用逐索引累加，同一 ID 可出现多次。

`python -m workbook.judge check 24 --backend both`

[CUDA](cuda.cu) · [Triton](triton_answer.py) · [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html)

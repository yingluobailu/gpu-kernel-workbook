# 23 · 变长 Softmax 的反向传播

前向阶段已保存每行有效前缀的概率 p。现在收到损失对这些概率的梯度 g，需要求损失对原始 logits 的梯度。例中 p 为 `[0.25,0.75]`，g 为 `[4,0]`。两者点积为 1，所以输出为 `[0.75,-0.75]`。

`solve(prob, upstream, lengths, dx, rows, width)`。三张浮点矩阵都是连续的 rows × width float32，lengths 是每行一个 int32，有效长度在 0 到 width 之间。维度标量为 int32。有效前缀中的输出为 `p[i] * (g[i] - sum(p*g))`，其余位置必须写精确的零。两张输入的尾部都可能含 NaN。空前缀整行置零，单元素前缀的梯度也是零。

Softmax 的一个 logit 会影响整行概率。先做行内点积，再从每个上游梯度中减去该点积，即可避免存储宽度平方大小的雅可比矩阵。CUDA 每行一个 128 线程块，跨步读取后用共享内存归约。Triton 每行一个程序，BLOCK 为覆盖行宽的最小二次幂，加载时同时屏蔽两张输入。非遮罩位置按绝对误差 1e-6、相对误差 4e-5 判定。

`python -m workbook.judge check 23 --backend both`

[CUDA](cuda.cu) · [Triton](triton_answer.py) · [前向 Softmax 练习](../08-masked-softmax/)

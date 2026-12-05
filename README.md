# GPU Kernel Workbook

Thirty-one GPU programming exercises with CUDA C++ and Triton solutions and a shared deterministic judge. Start with memory access and warp primitives, then tackle reductions, sparse graphs, sorting, model training and inference. Two labs connect individual kernels into a capacity-limited mixture-of-experts layer and an audio filter you can listen to. The judge compiles and runs native GPU code without PyTorch.

一套由浅入深的 GPU 编程练习题。每题包括中文题面、输入输出协议、提示、CUDA/Triton 双参考答案和可运行测试。

| 题号 | 练习 | 核心概念 |
| --- | --- | --- |
| 01 | [带步长的仿射变换](problems/01-strided-affine/) | 寻址、尾块掩码、合并访问 |
| 02 | [带 padding 的矩阵转置](problems/02-pitched-transpose/) | 非方阵、行跨度、shared memory 与 bank conflict |
| 03 | [Warp 正数投票](problems/03-warp-vote/) | ballot、popcount、部分 warp |
| 04 | [Warp 内排他前缀和](problems/04-warp-prefix/) | shuffle、associative scan、分组 |
| 05 | [带 Halo 的 3×3 模糊](problems/05-halo-blur/) | block 协作加载、同步、边界 |
| 06 | [带稳定平局规则的行最大值](problems/06-row-argmax/) | warp 与 block 两级归约、argmax |
| 07 | [分层全局归约](problems/07-hierarchical-sum/) | 多次 kernel launch 和逐轮部分和 |
| 08 | [数值稳定的前缀遮罩 Softmax](problems/08-masked-softmax/) | 融合归约、大 logits、空有效行 |
| 09 | [双阶段标签直方图](problems/09-tiled-histogram/) | shared atomics、热点争用、逐 tile 归并 |
| 10 | [变长残差 RMSNorm](problems/10-ragged-rmsnorm/) | 融合归约、变长遮罩、尾部零值 |
| 11 | [任意位置掩码的稳定 Top‑2](problems/11-masked-top2/) | 多候选归约、平局、缺失名次 |
| 12 | [重复列与空行的 CSR SpMV](problems/12-csr-spmv/) | 稀疏访存、间接索引、负载倾斜 |
| 13 | [稳定流压缩](problems/13-stable-compaction/) | tile 计数、全局扫描、稳定 scatter |
| 14 | [带列偏置和 ReLU 的分块矩阵乘法](problems/14-bias-relu-gemm/) | 块内数据复用、矩形尾块、融合写回 |
| 15 | [分组 4 位权重的矩阵向量乘法](problems/15-packed-int4-gemv/) | 位打包、分组零点、即时解码 |
| 16 | [读取变长 KV 缓存的流式注意力](problems/16-streaming-decode/) | 在线 Softmax、跨块缩放、变长前缀 |
| 17 | [压紧数组的行号与行内位置](problems/17-csr-locate/) | CSR 偏移、重复边界、并行二分 |
| 18 | [按最小顶点计数三角形](problems/18-triangle-census/) | 有向邻接表、交集、块内归约 |
| 19 | [BFS 下一层的确定性父节点](problems/19-frontier-parents/) | 入边遍历、前沿快照、最小父节点 |
| 20 | [有符号键的稳定行排序](problems/20-stable-row-sort/) | 双调排序、稳定平局、极值补位 |
| 21 | [按输出排名并行归并](problems/21-stable-merge/) | 有序流分界、并行二分、来源索引 |
| 22 | [跨窗口的分段前缀和](problems/22-segmented-scan/) | 结合律、段首标记、跨窗口进位 |
| 23 | [变长 Softmax 的反向传播](problems/23-softmax-backward/) | 向量与雅可比矩阵的乘积、遮罩归约 |
| 24 | [重复词元的嵌入表梯度](problems/24-embedding-backward/) | 重复索引、梯度累加、padding |
| 25 | [重叠最大池化的梯度回传](problems/25-pool-backward/) | 保存的索引、重叠窗口、逐像素回传 |
| 26 | [专家容量与稳定路由](problems/26-expert-slots/) | warp 投票、容量溢出、双向索引 |
| 27 | [按槽位执行专家线性层](problems/27-expert-linear/) | 间接加载、分组矩阵乘法、融合激活 |
| 28 | [专家结果与残差合并](problems/28-expert-combine/) | 掩码读取、两路门控、逐 token 写回 |
| 29 | [把波形切成居中的加窗帧](problems/29-windowed-frames/) | 重叠读取、时间轴与帧内坐标、边界补零 |
| 30 | [批量复数 FFT 与逆变换](problems/30-complex-fft/) | 位反转、基 2 蝶形、共享内存与跨 lane 交换 |
| 31 | [用重叠相加重建波形](problems/31-overlap-add/) | 并行收集、窗能量归一化、未覆盖采样 |

## 听一次 GPU 滤波

示例中先播放带 1024 Hz 干扰的 512 Hz 纯音，停顿四分之一秒，再以相同增益播放滤波后的波形。[试听前后对照 WAV](labs/audio-before-after.wav)

```sh
python -m workbook.audio_lab --backend both --wav comparison.wav
python -m workbook.audio_lab --backend cpu
```

实验把第 29–31 题串起来，对 4096 个采样加周期 Hann 窗，用 FFT 把每帧分解为频点，在干扰的正负频率附近各清除三个频点，再用逆 FFT 和重叠相加重建。程序先检查保留全部频点时的整段重建误差，再核对滤波后中段与已知纯音的差距。两端补零会使频谱展宽，因此滤波指标取首尾各去掉一个窗宽后的样本。只有 CPU 时也能完成实验和导出 WAV。

## 串联三道混合专家练习

运行 `python -m workbook.moe`，观察 65 个 token 的 130 条路由怎样在有限容量下分给 5 位专家。三道题在同一块 GPU 上直接传递路由表和专家输出。程序分别运行 CUDA 和 Triton 答案，在三步结束后检查中间结果，并用独立的逐 token 实现核对最终输出。

**为什么总容量够用，还会丢掉 224 条路由？** 运行 `python -m workbook.moe --sweep`，用同一批输入对比均衡路由与热点路由，同时测量整层 GPU 耗时。只有 CPU 也可以用 `--sweep --backend cpu` 复现实验中的接纳数和空槽数。[查看六组对照数据与实验方法](labs/moe-capacity.md)

## Quick start · 快速上手

使用 64 位 Python（已验证 3.11）。CUDA 评测依赖 NVIDIA 驱动和带 NVRTC 的 CUDA Toolkit（已验证 12.6）。Triton 评测需要 NVIDIA SM 8.0+，依赖文件分平台选择 Linux Triton 和 Windows 发行包。Apple GPU、AMD GPU 和在线不可信代码执行不在此评测器的支持范围内。

```sh
python -m pip install -r requirements-triton.txt
python -m workbook.judge list
python -m workbook.judge check 03 --backend both
python -m workbook.judge check all --backend both
```

只跑 CUDA 或 CPU 测试时，安装 `requirements.txt` 即可。Windows 若无法定位 NVRTC，请检查 `CUDA_PATH`；Linux 可用 `CUDA_HOME` 或动态链接器路径指定 CUDA Toolkit。

```sh
python -m workbook.judge check all --backend cuda
python -m unittest discover -s tests -v
```

## 性能实验 · Performance lab

同一道题通过评测后，可以继续测它在真实 GPU 上的表现。六组实验覆盖访存步长、矩阵行跨度、图像长宽比，以及 Softmax、稳定排序和分段扫描的行宽。每组使用三种输入形状，支持 CUDA、Triton 和自己的答案。

```sh
python -m workbook.bench all
python -m workbook.bench pitch --backend cuda --submission labs/transpose_direct.cu
```

保存两次实验的 JSON 后，可以逐个输入形状对比耗时中位数、波动范围和加速比。[进入实验手册](labs/README.md#比较两次测速)

## 从空白答案开始

在仓库根目录运行 `start`，生成只含必需函数签名的练习文件，再按题面实现。以下命令以第 13 题为例，模板包含计数、扫描和写回三个入口。重复运行会保留已经写过的文件。用 `--dir` 可选择另一个练习目录。

```sh
python -m workbook.judge start 13 --backend cuda
python -m workbook.judge cases 13
python -m workbook.judge check 13 --backend cuda --submission submissions/13-stable-compaction.cu
```

Triton 使用相同的流程，把 `start` 的后端改为 `triton` 即可生成 Python 文件。生成模板和查看用例只需要 Python 与 NumPy。

### 复现一次失败

用例编号从 1 开始。`cases` 按题面顺序列出形状和参数。第 13 题的第 6 例有 257 个元素，刚好跨过一个 256 元素的块。下列命令只生成并运行这一例。

```sh
python -m workbook.judge check 13 --backend cuda --submission submissions/13-stable-compaction.cu --case 6 --seed 2026
```

省略 `--case` 可在同一种子下检查整题。改变 `--seed` 会重新生成随机部分，形状和刻意构造的边界保持一致。默认种子为 343。数值判定失败时，评测器会打印含题号、后端、设备、用例编号、种子和提交路径的复测命令。在相同代码和 NumPy 环境下运行即可重建输入。[NumPy 随机数生成器文档](https://numpy.org/doc/stable/reference/random/generator.html)

## 提交自己的实现

先读题面并按缓冲区、标量和编译期参数顺序编写 `solve`。CUDA 入口声明为 `extern "C" __global__ void solve(...)`，Triton 入口使用 `@triton.jit`。多阶段题的同一文件还需提供题面列出的入口。输出缓冲区由判题器分配，所有数组在设备侧按行连续，题目 02 的 padding 由显式 `pitch` 表示。

```sh
python -m workbook.judge check 04 --backend cuda --submission my_scan.cu
python -m workbook.judge check 04 --backend triton --submission my_scan.py
```

提交仅在本机运行。只评测可信代码，Triton 提交会作为 Python 模块导入。数值不符返回退出码 1，运行或工具链错误返回 2。用 `--device` 可以指定 CUDA 设备。

## 测试覆盖

GitHub Actions 会在 Windows 和 Linux 上运行 CPU 参考测试；GPU 真机结果单独验证。

- 两个 GPU 后端共用 228 个确定性用例和 NumPy 对照实现，另有明确写出期望结果的 CPU 测试。
- 检查空输入、非整块尾部、带 NaN 的 padding、全负行、跨 warp 平局、超过百万元素的多轮归约、大 logits 和空 Softmax 前缀，以及 CSR 长短行、Top‑2 重复分值和跨 block 稳定写回。
- 整数与可精确比较的浮点例使用精确判定。全局浮点求和、Softmax 及其反向传播、RMSNorm、流式注意力、FFT 和波形重建使用误差容限。遮罩输出、空注意力头和窗能量为零的采样须为精确的零。多阶段题检查约定的中间缓冲区。
- 评测使用 NVRTC 或 Triton 编译出 CUBIN，再通过 CUDA Driver API 启动。Triton 版本锁定在 3.3 系列，因为本地启动适配该版本的 ABI。

Windows 实测环境为 RTX 3060 Laptop GPU（SM 8.6）、CUDA Toolkit 12.6、Python 3.11 和 Triton Windows 3.3.1。两种实现通过 456 项 GPU 检查，Compute Sanitizer memcheck 报告 0 项错误。可用以下命令复做内存检查。

```sh
compute-sanitizer --tool memcheck --error-exitcode 99 python -m workbook.judge check all --backend both
```

参考 [NVIDIA CUDA SIMT Kernel 指南](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)、[NVRTC 官方文档](https://docs.nvidia.com/cuda/archive/12.6.1/nvrtc/index.html)、[Triton 教程](https://triton-lang.org/main/getting-started/tutorials/)及 [Windows Triton 安装说明](https://github.com/triton-lang/triton-windows)。
